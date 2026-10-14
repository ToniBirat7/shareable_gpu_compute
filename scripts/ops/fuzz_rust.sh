#!/usr/bin/env bash
# Coverage-guided fuzzing of what the worker reads from a stranger (4.15,
# Sprint T): a join link, a pool's proof and word, a probe's hello, a weights
# file, a certificate, and a request to a machine that stands to coordinate. The Python readers have `fuzz.py`; this is the same
# for the Rust ones.
#
#   ./scripts/ops/fuzz_rust.sh [seconds per target, default 60] [target ...]
#
# Needs a nightly toolchain and cargo-fuzz, which is why it is not a stage of
# `verify.sh`:
#   rustup toolchain install nightly --profile minimal && cargo install cargo-fuzz --locked
#
# `worker/fuzz` builds the worker's own sources as a library and calls
# `fuzzing::<target>` (the end of `worker/src/main.rs`). A finding is a panic:
# the input is left in `worker/fuzz/artifacts/<target>/` and this exits 1.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../worker"

SECONDS_EACH="${1:-60}"
shift || true
TARGETS=("$@")
[ "${#TARGETS[@]}" -gt 0 ] || TARGETS=(link word hello file certificate ballot)

# Its own target directory: a sanitised build shares nothing with the worker's.
TARGET_DIR="${DSCP_FUZZ_TARGET:-$(sed -n 's/^target-dir *= *"\(.*\)"/\1/p' .cargo/config.toml)-fuzz}"

# Something valid to start from, where chance would take long to make one.
mkdir -p fuzz/corpus/word fuzz/corpus/certificate fuzz/corpus/link fuzz/corpus/ballot
printf 'GET /api/v1/pool/candidate HTTP/1.1\r\n\r\n' > fuzz/corpus/ballot/ask
printf 'POST /api/v1/pool/ballot HTTP/1.1\r\ncontent-length: 95\r\n\r\n{"ballot":{"term":1,"candidate":"a","voter":"b","voter_key":"00","signature":"00"},"roster":null}' > fuzz/corpus/ballot/give
python3 -c 'import json; print(json.dumps(json.load(open("coord.selftest.json"))["statement"]))' > fuzz/corpus/word/selftest
python3 -c 'import sys; sys.stdout.buffer.write(bytes.fromhex(open("pin.selftest.hex").read().strip()))' > fuzz/corpus/certificate/selftest
printf 'http://192.0.2.1:47615/join#dscp1,p=%s,o=47615,s=47616,a=192.0.2.1+fe80::1,t=ABCDEFGH' "$(tr -d '\n' < pin.selftest.id)" > fuzz/corpus/link/shape

failed=0
for target in "${TARGETS[@]}"; do
  printf '\n-- %s, %s s\n' "$target" "$SECONDS_EACH"
  CARGO_TARGET_DIR="$TARGET_DIR" cargo +nightly fuzz run "$target" -- \
    -max_total_time="$SECONDS_EACH" -max_len=4096 -print_final_stats=1 2>&1 \
    | grep -E 'stat::number_of_executed_units|stat::new_units_added|panicked|ERROR|SUMMARY|Test unit written' \
    || true
  if ls "fuzz/artifacts/$target"/crash-* >/dev/null 2>&1; then
    echo "   FOUND: fuzz/artifacts/$target"
    failed=1
  fi
done
exit "$failed"
