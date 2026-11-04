#!/usr/bin/env bash
# Everything that can say this repo is broken, in one command.
#
#   ./scripts/ops/verify.sh            # all of it
#   ./scripts/ops/verify.sh --fast     # skip the torch image, the dashboard and the wiped machine
#
# CI was removed in August 2026 and is back on pull requests only
# (`.github/workflows/ci.yml`), so a push to master is verified here or not at
# all. That only works if there is one thing to run: before this, `cargo test`
# ran in no automation at all and the trainer ran in none either, so "the
# tests pass" meant the Python suite and nothing else.
#
# Every stage runs even if an earlier one fails, and the summary at the end says
# which. Stopping at the first failure hides the other three, and a person who
# has to run this four times to find four problems stops running it.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

FAST=0
[ "${1:-}" = "--fast" ] && FAST=1

declare -a NAMES=() RESULTS=()

stage() {
  local name="$1"; shift
  printf '\n\033[1m── %s ──\033[0m\n' "$name"
  if "$@"; then
    NAMES+=("$name"); RESULTS+=(ok)
  else
    NAMES+=("$name"); RESULTS+=("FAILED")
  fi
}

stage "ruff"            ./scripts/ops/test.sh uv run ruff check daemon/ tests/ scripts/
stage "mypy"            ./scripts/ops/test.sh uv run mypy daemon/
stage "pytest"          ./scripts/ops/test.sh uv run pytest tests/ -q

if [ "$FAST" -eq 0 ]; then
  # The same suite against a CPU torch, which is the only way the trainer and
  # the tensor half of the wire run at all.
  stage "pytest (torch)"   ./scripts/ops/test.sh --torch uv run pytest tests/ -q
  stage "regression eval"  ./scripts/ops/test.sh --torch uv run python3 scripts/ops/regression_eval.py
fi

if command -v cargo >/dev/null 2>&1; then
  # **`CARGO_TARGET_DIR`, not `--manifest-path` alone.** `worker/.cargo/config.toml`
  # redirects the build tree off the system disk, and cargo reads that config
  # relative to the *working directory* - so running from the repo root with
  # `--manifest-path` silently ignored it and built a second 2.1 GB tree inside
  # the repo. Two trees, and the config's own comment says there is one.
  #
  # Read out of the config rather than repeated here, so there is one place the
  # path is written down.
  CARGO_TARGET_DIR=$(sed -n 's/^target-dir *= *"\(.*\)"/\1/p' worker/.cargo/config.toml)
  export CARGO_TARGET_DIR
  stage "cargo build"   cargo build --manifest-path worker/Cargo.toml
  stage "cargo test"    cargo test --manifest-path worker/Cargo.toml
  stage "cargo clippy"  cargo clippy --manifest-path worker/Cargo.toml -- -D warnings
  stage "cargo fmt"     cargo fmt --manifest-path worker/Cargo.toml --check
else
  NAMES+=("cargo"); RESULTS+=("skipped: no cargo on this machine")
fi

# The release chain, which is shell rather than Python or Rust and so ran in
# nothing before this. `test_upgrade.sh` skips itself unless dist/ has been
# built, because building it is a four-minute static release build and this
# command is meant to be run often.
stage "install.sh"      ./tests/integration/test_install.sh
stage "upgrade"         ./tests/integration/test_upgrade.sh
# A coordinator from the binary alone, in an empty home (D36). Uses the debug
# build the cargo stage just made, and skips itself without one.
stage "coordinator"     ./tests/integration/test_coordinator.sh
# A code with no address finds its pool through DNS, in a namespace of its own
# (rung 3), and is sent only on a yes typed at a terminal.
stage "join by DNS"     ./tests/integration/test_join_dns.sh
# A machine on another version aligns to the pool's release (4.7). Needs the
# signing key, and skips itself without it.
stage "align"           ./tests/integration/test_align.sh
# What the desktop package's scripts do to a firewall, against stand-ins.
stage "firewall pkg"    ./tests/integration/test_firewall_pkg.sh

# Pure text in, ratios out - no node, no browser, and fast enough that it runs
# under --fast too. A token edited in the dark block and forgotten in the light
# one is the failure this catches, and neither tsc nor a screenshot would.
stage "contrast"        uv run scripts/ops/contrast.py

# Coverage-guided fuzzing of what reads a stranger's bytes (4.15): every
# target 15 s, which is millions of inputs each. `uv run --with atheris` fetches
# the fuzzer the first time.
stage "fuzz"            uv run -q --with atheris scripts/ops/fuzz.py

# Known vulnerabilities in the Python, Rust and npm trees (ZERO_SETUP 4.15).
# Needs the network for the advisory databases, and passes with a line saying
# so when there is none.
stage "audit"           ./scripts/ops/audit.sh

if [ "$FAST" -eq 0 ] && [ -d dashboard/node_modules ]; then
  stage "tsc"           npx --prefix dashboard tsc --noEmit --project dashboard
  # The pages in Chromium against a demo pool, from this checkout's export
  # (`tests/integration/test_pages.py`). On the host: the test image has no
  # browser, so the pytest stage above skips them.
  stage "pages"         bash -c 'cd dashboard && DSCP_EXPORT=1 npx next build >/dev/null && cd .. && uv run -q --extra dev pytest tests/integration/test_pages.py -q'
elif [ "$FAST" -eq 0 ]; then
  NAMES+=("tsc"); RESULTS+=("skipped: dashboard/node_modules absent, run npm install")
fi

# The desktop app (D31). The sidecar first: `tauri-build` refuses to compile
# without the worker binary it bundles, so this also rebuilds the static worker.
if [ "$FAST" -eq 0 ] && [ -d desktop/node_modules ] && command -v cargo >/dev/null 2>&1; then
  stage "desktop tsc"     npx --prefix desktop tsc --noEmit --project desktop
  stage "desktop sidecar" ./desktop/scripts/sidecar.sh
  # Its own target dir, read from its config as the worker's is: the sidecar is
  # copied beside the app as `debug/dscp-worker`, the worker's own debug build.
  DESKTOP_TARGET=$(sed -n 's/^target-dir *= *"\(.*\)"/\1/p' desktop/src-tauri/.cargo/config.toml)
  stage "desktop test"    env CARGO_TARGET_DIR="$DESKTOP_TARGET" cargo test --manifest-path desktop/src-tauri/Cargo.toml
  stage "desktop clippy"  env CARGO_TARGET_DIR="$DESKTOP_TARGET" cargo clippy --manifest-path desktop/src-tauri/Cargo.toml --all-targets -- -D warnings
  stage "desktop fmt"     cargo fmt --manifest-path desktop/src-tauri/Cargo.toml --check
elif [ "$FAST" -eq 0 ]; then
  NAMES+=("desktop"); RESULTS+=("skipped: desktop/node_modules absent, run npm install there")
fi

# A container with no Python and no checkout joins a pool from a link and is
# registered and idle (ZERO_SETUP section 7). Last, because the first run on a
# machine downloads PyTorch; it builds the static worker itself.
if [ "$FAST" -eq 0 ]; then
  stage "wiped"         ./tests/integration/test_wiped.sh
  # The lab-server image, joined by link and idle (ZERO_SETUP 4.14).
  stage "image"         ./tests/integration/test_image.sh
fi

printf '\n\033[1m── summary ──\033[0m\n'
failed=0
for i in "${!NAMES[@]}"; do
  case "${RESULTS[$i]}" in
    ok)       printf '  \033[32mok\033[0m       %s\n' "${NAMES[$i]}" ;;
    FAILED)   printf '  \033[31mFAILED\033[0m   %s\n' "${NAMES[$i]}"; failed=1 ;;
    *)        printf '  \033[33m-\033[0m        %s (%s)\n' "${NAMES[$i]}" "${RESULTS[$i]}" ;;
  esac
done
exit "$failed"
