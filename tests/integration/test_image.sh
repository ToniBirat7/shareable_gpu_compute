#!/usr/bin/env bash
# The lab-server image (ZERO_SETUP 4.14), used the way its header says: one run
# to join a pool from a link, one to be the agent, a volume between them.
#
#   ./tests/integration/test_image.sh
#
# The pool is a coordinator on this machine from the same static binary, as in
# test_wiped.sh. The image is built here and removed after, with the base it
# pulled if it had to. Runs as this user, so what the volume holds is removable.
# No GPU is claimed: this machine's Docker has no NVIDIA runtime, so the image
# is shown to join and be idle, which is the part that does not need one.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TARGET=$(sed -n 's/^target-dir *= *"\(.*\)"/\1/p' worker/.cargo/config.toml)
DATA=$(dirname "$TARGET")
BASE=debian:bookworm-slim
TAG=dscp-lab:test
PASS=0
FAIL=0

ok()  { PASS=$((PASS + 1)); printf '  ok    %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf '  FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '%s\n' "$2"; }

for tool in docker curl python3 cargo; do
  command -v "$tool" >/dev/null 2>&1 || { echo "  skipped: no $tool"; exit 0; }
done
docker info >/dev/null 2>&1 || { echo "  skipped: docker is not running"; exit 0; }
curl -fsI -m 10 -o /dev/null https://pypi.org/simple/ || { echo "  skipped: no network to PyPI"; exit 0; }

HOST=$(rustc -vV | sed -n 's/^host: //p')
if [ -z "${DSCP_WORKER_STATIC:-}" ]; then
  (cd worker && RUSTFLAGS="-C target-feature=+crt-static" cargo build -q --release --target "$HOST") \
    || { echo "  FAIL  the static worker did not build"; exit 1; }
fi
BIN="${DSCP_WORKER_STATIC:-$TARGET/$HOST/release/dscp-worker}"

mkdir -p "$DATA/tmp"
WORK=$(mktemp -d "$DATA/tmp/image.XXXXXX")
NAME="dscp-image-$$"
PID=""
HAD_BASE=0
docker image inspect "$BASE" >/dev/null 2>&1 && HAD_BASE=1
cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1
  [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null
  wait 2>/dev/null
  docker rmi "$TAG" >/dev/null 2>&1
  [ "$HAD_BASE" = 0 ] && docker rmi "$BASE" >/dev/null 2>&1
  rm -rf "${WORK:?}"
}
trap cleanup EXIT

if DSCP_WORKER_STATIC="$BIN" ./scripts/ops/image.sh "$TAG" > "$WORK/build.log" 2>&1; then
  ok "the image builds from the static worker"
else
  bad "the image did not build" "$(tail -10 "$WORK/build.log")"
  echo "  $PASS passed, $FAIL failed"
  exit 1
fi

POOL_CACHE="$(d="${DSCP_DATA:-/run/media/tonibirat/New Volume}"; [ -d "$d" ] && echo "$d/dscp/cache" || echo "${XDG_CACHE_HOME:-$HOME/.cache}")/dscp-test-pip"
WHEELS="$DATA/wiped-pip/http-v2"
mkdir -p "$POOL_CACHE" "$WHEELS" "$WORK/pool" "$WORK/data/pip-cache/http-v2"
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

# `--mount`, not `-v`: the data partition's path has a space in it.
RUN=(docker run --network host --user "$(id -u):$(id -g)"
     --mount "type=bind,source=$WORK/data,target=/data"
     --mount "type=bind,source=$WHEELS,target=/data/pip-cache/http-v2")

# With no arguments it checks the machine: the default command.
"${RUN[@]}" --rm "$TAG" > "$WORK/doctor.log" 2>&1
if grep -q "DSCP_HOME  *: /data" "$WORK/doctor.log"; then
  ok "run with no arguments, it says what the machine has"
else
  bad "the default command did not run" "$(tail -5 "$WORK/doctor.log")"
fi

if "${RUN[@]}" --rm "$TAG" join "$link" --name image-pc > "$WORK/join.log" 2>&1 \
    && [ -s "$WORK/data/pool.json" ]; then
  ok "one run joins the pool from a link and leaves pool.json on the volume"
else
  bad "join did not leave a pool.json on the volume" "$(tail -8 "$WORK/join.log")"
fi

"${RUN[@]}" -d --name "$NAME" -e DSCP_GUARD=0 "$TAG" agent >/dev/null
state() { python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s["state"], s["connected"], len(s["problems"]))' \
  "$WORK/data/status.json" 2>/dev/null; }
listed() { curl -fs -m 5 "$URL/api/v1/workers" | python3 -c 'import json,sys; print([w["node_id"] for w in json.load(sys.stdin)["workers"]])' 2>/dev/null; }

# Up to 25 minutes: the first run on a machine downloads PyTorch.
for _ in $(seq 1 300); do
  [ "$(state)" = "idle True 0" ] && listed | grep -q "image-pc" && break
  [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = true ] || break
  sleep 5
done
docker logs "$NAME" > "$WORK/agent.log" 2>&1
if [ "$(state)" = "idle True 0" ] && listed | grep -q "image-pc"; then
  ok "the second run is the agent: registered and idle, with nothing wrong, its runtime built on the volume"
else
  bad "the agent did not reach registered and idle" "state: $(state); listed: $(listed)
$(tail -15 "$WORK/agent.log")"
fi
if docker exec "$NAME" sh -c 'command -v python3 python' >/dev/null 2>&1; then
  bad "the image carries a Python of its own"
else
  ok "the image carries no Python: the runtime on the volume is the pool's"
fi

echo "  $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
