#!/usr/bin/env bash
# The wiped-machine harness (ZERO_SETUP section 7): a container with no
# Python, no repository and no `$DSCP_HOME`, in which the release binary alone
# joins a pool from a link and reaches "registered and idle".
#
#   ./tests/integration/test_wiped.sh
#
# The pool is a coordinator on this machine, from the same static binary. The
# container shares the host's network and nothing else: the binary, an empty
# home, and pip's wheel cache, so only the first run downloads PyTorch. Not its
# Python: that it must fetch from its pool. It runs as this user, so what it
# leaves is removable.
#
# Slow the first time on a machine (PyTorch for the CPU, a few hundred MB, kept
# on the data partition), a few minutes after.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TARGET=$(sed -n 's/^target-dir *= *"\(.*\)"/\1/p' worker/.cargo/config.toml)
DATA=$(dirname "$TARGET")
IMAGE=debian:bookworm-slim
PASS=0
FAIL=0

ok()  { PASS=$((PASS + 1)); printf '  ok    %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf '  FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '%s\n' "$2"; }

for tool in docker curl python3 cargo; do
  command -v "$tool" >/dev/null 2>&1 || { echo "  skipped: no $tool"; exit 0; }
done
docker info >/dev/null 2>&1 || { echo "  skipped: docker is not running"; exit 0; }
curl -fsI -m 10 -o /dev/null https://pypi.org/simple/ || { echo "  skipped: no network to PyPI"; exit 0; }

# The release's shape: static, so it runs on whatever libc the image has.
HOST=$(rustc -vV | sed -n 's/^host: //p')
if [ -z "${DSCP_WORKER_STATIC:-}" ]; then
  (cd worker && RUSTFLAGS="-C target-feature=+crt-static" cargo build -q --release --target "$HOST") \
    || { echo "  FAIL  the static worker did not build"; exit 1; }
fi
BIN="${DSCP_WORKER_STATIC:-$TARGET/$HOST/release/dscp-worker}"

mkdir -p "$DATA/tmp"
WORK=$(mktemp -d "$DATA/tmp/wiped.XXXXXX")
NAME="dscp-wiped-$$"
PID=""
PULLED=0
cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1
  [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null
  wait 2>/dev/null
  [ "$PULLED" = 1 ] && docker rmi "$IMAGE" >/dev/null 2>&1
  rm -rf "${WORK:?}"
}
trap cleanup EXIT

# The pool: its pip cache is the one the other harnesses share, which holds the
# Python it builds on and hands on.
POOL_CACHE="$(d="${DSCP_DATA:-/run/media/tonibirat/New Volume}"; [ -d "$d" ] && echo "$d/dscp/cache" || echo "${XDG_CACHE_HOME:-$HOME/.cache}")/dscp-test-pip"
WHEELS="$DATA/wiped-pip/http-v2"
mkdir -p "$POOL_CACHE" "$WHEELS" "$WORK/pool" "$WORK/home/pip-cache/http-v2"
ln -s "$POOL_CACHE" "$WORK/pool/pip-cache"
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
URL="http://127.0.0.1:$PORT"
CLEAN=(env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN -u DSCP_WEB_DIR
       DSCP_HOME="$WORK/pool")
( cd "$WORK" && exec "${CLEAN[@]}" "$BIN" coordinator --host 127.0.0.1 --port "$PORT" ) > "$WORK/pool.log" 2>&1 &
PID=$!
up=0
for _ in $(seq 1 150); do
  curl -fs -m 2 -o /dev/null "$URL/health" && { up=1; break; }
  kill -0 "$PID" 2>/dev/null || break
  sleep 2
done
if [ "$up" != 1 ]; then
  bad "the pool never answered" "$(tail -20 "$WORK/pool.log")"
  echo "  $PASS passed, $FAIL failed"
  exit 1
fi
link=$("${CLEAN[@]}" "$BIN" coordinator invite 2>&1 | sed -n 's/^  dscp join \(http[^ ]*\)$/\1/p')
[ -n "$link" ] || { bad "the pool gave no invitation"; echo "  $PASS passed, $FAIL failed"; exit 1; }

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker pull -q "$IMAGE" >/dev/null || { bad "cannot pull $IMAGE"; echo "  $PASS passed, $FAIL failed"; exit 1; }
  PULLED=1
fi
# `--mount`, not `-v`: the data partition's path has a space in it.
docker run -d --name "$NAME" --network host --user "$(id -u):$(id -g)" \
  -e HOME=/home/dscp -e DSCP_HOME=/home/dscp -e DSCP_GUARD=0 \
  --mount "type=bind,source=$BIN,target=/usr/local/bin/dscp,readonly" \
  --mount "type=bind,source=$WORK/home,target=/home/dscp" \
  --mount "type=bind,source=$WHEELS,target=/home/dscp/pip-cache/http-v2" \
  "$IMAGE" sh -c 'for p in python3 python; do command -v "$p" && { echo "this image has $p"; exit 3; }; done
                  dscp join "$1" --name wiped-pc && exec dscp agent' sh "$link" >/dev/null
state() { python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s["state"], s["connected"], len(s["problems"]))' \
  "$WORK/home/status.json" 2>/dev/null; }
listed() { curl -fs -m 5 "$URL/api/v1/workers" | python3 -c 'import json,sys; print([w["node_id"] for w in json.load(sys.stdin)["workers"]])' 2>/dev/null; }

# Up to 25 minutes: the first run on a machine downloads PyTorch.
for _ in $(seq 1 300); do
  [ "$(state)" = "idle True 0" ] && listed | grep -q "wiped-pc" && break
  [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = true ] || break
  sleep 5
done

# Read from a file: `docker logs | grep -q` fails under pipefail when grep
# stops reading at its first match.
LOG="$WORK/agent.log"
docker logs "$NAME" > "$LOG" 2>&1
if grep -q "this image has" "$LOG"; then
  bad "the image is not wiped: it has a Python" "$(head -3 "$LOG")"
fi
if [ "$(state)" = "idle True 0" ] && listed | grep -q "wiped-pc"; then
  ok "a machine with no Python and no checkout joins from a link and is registered and idle, with nothing wrong"
else
  bad "the wiped machine did not reach registered and idle" "state: $(state); listed: $(listed)
$(tail -15 "$LOG")"
fi
if grep -q "fetching Python [0-9.]* from the pool" "$LOG" && ! grep -q "from GitHub" "$LOG" \
    && grep -q "on Python 3.12.15, standalone" "$LOG"; then
  ok "its Python is the pinned standalone one, fetched from its pool"
else
  bad "its Python did not come from the pool" "$(grep -i "fetching\|standalone\|github\|on python" "$LOG" | tail -6)"
fi
py=$(ls -d "$WORK/home/runtime"/*/bin/python3 2>/dev/null | head -1)
if [ -n "$py" ] && [ ! -e "$(dirname "$(dirname "$py")")/pyvenv.cfg" ]; then
  ok "it built its runtime by itself on first need, an interpreter of its own and not a venv"
else
  bad "no runtime of its own was built" "$(ls -la "$WORK/home/runtime" 2>&1)"
fi

echo "  $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
