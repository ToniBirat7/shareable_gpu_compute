#!/usr/bin/env bash
# A machine with nothing on it becomes a coordinator from the binary alone (D36).
#
#   ./tests/integration/test_coordinator.sh
#
# The wiped-machine half of `docs/design/ZERO_SETUP.md`'s test: an empty
# `DSCP_HOME`, no checkout on the path, no secrets in the environment, and one
# command. What has to come out is an orchestrator that is not open (it made
# its own secrets), that serves the web page from the same port when the build
# carries one, and that stops when told to.
#
# Loopback only, on a port nothing else has, so running it disturbs nothing.
# The first start builds the coordinator's Python environment with pip; the
# wheels are kept in a cache outside the scratch home so that only the first
# run on a machine downloads them.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TARGET=$(sed -n 's/^target-dir *= *"\(.*\)"/\1/p' worker/.cargo/config.toml)
BIN="${DSCP_WORKER_BIN:-$TARGET/debug/dscp-worker}"
PASS=0
FAIL=0

ok()  { PASS=$((PASS + 1)); printf '  ok    %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf '  FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '%s\n' "$2"; }

if [ ! -x "$BIN" ]; then
  echo "  skipped: no $BIN - build the worker first"
  exit 0
fi
for tool in curl python3; do
  command -v "$tool" >/dev/null 2>&1 || { echo "  skipped: no $tool"; exit 0; }
done

WORK=$(mktemp -d)
PID=""
trap '[ -n "$PID" ] && kill "$PID" 2>/dev/null; rm -rf "$WORK"' EXIT
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/dscp-test-pip"
mkdir -p "$CACHE" "$WORK/home"
ln -s "$CACHE" "$WORK/home/pip-cache"
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
URL="http://127.0.0.1:$PORT"

# Nothing a developer's shell would lend it: no checkout, no secrets, no pages.
clean() {
  env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
      -u DSCP_WEB_DIR DSCP_HOME="$WORK/home" "$@"
}

# `exec`, so the process waited on and signalled below is the coordinator and
# not a shell around it: without it SIGTERM stopped the shell, the check passed,
# and every run left an orchestrator behind.
( cd "$WORK" && exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET \
    -u DSCP_OPERATOR_TOKEN -u DSCP_WEB_DIR DSCP_HOME="$WORK/home" \
    "$BIN" coordinator --host 127.0.0.1 --port "$PORT" ) > "$WORK/log" 2>&1 &
PID=$!

up=0
for _ in $(seq 1 150); do
  curl -fs -m 2 -o /dev/null "$URL/health" && { up=1; break; }
  kill -0 "$PID" 2>/dev/null || break
  sleep 2
done
if [ "$up" = 1 ]; then
  ok "an empty home and one command: the orchestrator answers"
else
  bad "the coordinator never answered on $URL" "$(tail -20 "$WORK/log")"
  echo "  $PASS passed, $FAIL failed"
  exit 1
fi

# ── it is not open ───────────────────────────────────────────────────────────
SECRETS="$WORK/home/coordinator/secrets.json"
if [ -f "$SECRETS" ] && [ "$(stat -c %a "$SECRETS")" = 600 ]; then
  ok "it made its own secrets, readable by nobody else"
else
  bad "no secrets file at mode 600" "$(ls -la "$WORK/home/coordinator" 2>&1)"
fi
health=$(curl -fs -m 5 "$URL/api/v1/health")
if printf '%s' "$health" | python3 -c 'import json,sys; s=json.load(sys.stdin)["security"]; sys.exit(0 if s["enforced"] and s["operator_token_set"] else 1)'; then
  ok "authentication is enforced from the first request"
else
  bad "the orchestrator came up open" "$health"
fi
# A cancel, because it has no body: a submit is validated before it is
# authorised, so an empty one answers 422 whoever sent it.
code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' -X DELETE "$URL/api/v1/jobs/no-such-job")
case "$code" in
  401|403) ok "an operator's request without the token is refused ($code)" ;;
  *) bad "DELETE /jobs/... without a token answered $code" ;;
esac
shown=$(clean "$BIN" coordinator secrets 2>&1)
token=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["operator_token"])' "$SECRETS")
if printf '%s' "$shown" | grep -q "DSCP_OPERATOR_TOKEN=$token" && printf '%s' "$shown" | grep -q "DSCP_ENROLMENT_SECRET="; then
  ok "\`coordinator secrets\` prints what a joining machine needs"
else
  bad "\`coordinator secrets\` did not print the pool's secrets" "$shown"
fi
if grep -q "$token" "$WORK/log"; then
  bad "the operator token was written to the coordinator's output"
else
  ok "the secrets are not in its output"
fi
code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' -X DELETE -H "authorization: Bearer $token" "$URL/api/v1/jobs/no-such-job")
case "$code" in
  401|403) bad "the operator token it made is not accepted ($code)" ;;
  *) ok "the operator token it made is accepted (a missing job answers $code, not a refusal)" ;;
esac

# ── the same port serves the API and, when carried, the pages ────────────────
if curl -fs -m 5 "$URL/api/v1/workers" | python3 -c 'import json,sys; json.load(sys.stdin)["workers"]' 2>/dev/null; then
  ok "the API answers"
else
  bad "GET /api/v1/workers did not answer with a pool"
fi
if grep -q "web page : not in this build" "$WORK/log"; then
  echo "  note  this build carries no web page (dashboard/out was not built); pages not checked"
else
  page=$(curl -fs -m 5 "$URL/")
  if printf '%s' "$page" | grep -qi "<html"; then
    ok "the web page is served from the same port"
  else
    bad "GET / did not return a page" "$(printf '%s' "$page" | head -c 300)"
  fi
  for path in fleet jobs runs runs/view me me/device join ledger; do
    code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$URL/$path/")
    [ "$code" = 200 ] || bad "/$path/ answered $code"
  done
  [ "$FAIL" = 0 ] && ok "every page of the dashboard is there"
  # Every script the page names is served, and none of them calls the proxy
  # path of the server build: nothing answers `/api/daemon` here, and a page
  # built that way loads perfectly and shows an empty pool for ever.
  scripts=$(printf '%s' "$page" | grep -o '/_next/static/[^"]*\.js' | sort -u)
  missing=""; proxied=""
  for asset in $scripts; do
    body=$(curl -s -m 5 -w '\n%{http_code}' "$URL$asset")
    [ "$(printf '%s' "$body" | tail -1)" = 200 ] || missing="$missing $asset"
    printf '%s' "$body" | grep -q 'api/daemon' && proxied="$proxied $asset"
  done
  if [ -n "$scripts" ] && [ -z "$missing" ]; then
    ok "and so are the scripts it loads"
  else
    bad "scripts the page names were not served:$missing"
  fi
  if [ -z "$proxied" ]; then
    ok "the page calls the API on the port it was served from"
  else
    bad "the page was built to call /api/daemon, which nothing here answers:$proxied"
  fi
fi

# ── the owner's link, and the page in a real browser ─────────────────────────
link=$(clean "$BIN" coordinator link 2>&1)
if printf '%s' "$link" | grep -q "http://127.0.0.1:$PORT/#operator=$token"; then
  ok "\`coordinator link\` names this port and carries the owner's token in the fragment"
else
  bad "\`coordinator link\` did not print the owner's link for port $PORT" "$link"
fi
BROWSER=$(command -v chromium || command -v chromium-browser || command -v google-chrome || true)
if grep -q "web page : not in this build" "$WORK/log" || [ -z "$BROWSER" ]; then
  echo "  note  no page in this build, or no Chromium here; the page was not opened in a browser"
else
  shot() {  # the DOM after the page's scripts have run and its requests have answered
    timeout 60 "$BROWSER" --headless --disable-gpu --no-first-run --user-data-dir="$WORK/profile" \
      --virtual-time-budget=8000 --dump-dom "$1" 2>/dev/null
  }
  dom=$(shot "$URL/fleet/")
  if printf '%s' "$dom" | grep -q "No workers have joined"; then
    ok "in a browser, the page reads the pool from the port it was served on"
  else
    bad "the fleet page did not show the pool" "$(printf '%s' "$dom" | grep -o 'Cannot reach the orchestrator[^<]*' | head -1)"
  fi
  shot "$URL/#operator=$token" >/dev/null
  # In its local storage, not merely in its history, which keeps the address.
  if grep -raqs "$token" "$WORK/profile/Default/Local Storage"; then
    ok "opening the owner's link leaves the token in that browser"
  else
    bad "the owner's link was opened and the browser kept nothing"
  fi
fi

# ── what keeps it running, and what its timers run ───────────────────────────
out=$(clean "$BIN" coordinator backup 2>&1)
if ls "$WORK/home/backups"/orchestrator-*.db >/dev/null 2>&1; then
  ok "\`coordinator backup\` copies the database while it is being served"
else
  bad "\`coordinator backup\` left no copy" "$out"
fi
if out=$(clean "$BIN" coordinator snapshot 2>&1); then
  ok "\`coordinator snapshot\` reads the running orchestrator on its own port"
else
  bad "\`coordinator snapshot\` failed" "$out"
fi
out=$(XDG_CONFIG_HOME="$WORK/cfg" clean "$BIN" service install --coordinator --no-start 2>&1)
units="$WORK/cfg/systemd/user"
if [ "$(ls "$units" 2>/dev/null | wc -l)" = 5 ] \
   && grep -q "ExecStart=\"$BIN\" coordinator$" "$units/dscp-coordinator.service" \
   && grep -q "DSCP_HOME=$WORK/home" "$units/dscp-coordinator.service"; then
  ok "\`service install --coordinator\` writes five units for this binary and this home"
else
  bad "the units were not written as expected" "$out"
fi
if command -v systemd-analyze >/dev/null 2>&1; then
  if out=$(systemd-analyze --user verify "$units"/*.service "$units"/*.timer 2>&1); then
    ok "and systemd accepts every one of them"
  else
    bad "systemd-analyze rejects the units" "$out"
  fi
fi

# ── it stops when told ───────────────────────────────────────────────────────
kill -TERM "$PID"
gone=0
for _ in $(seq 1 20); do
  kill -0 "$PID" 2>/dev/null || { gone=1; break; }
  sleep 0.5
done
if [ "$gone" = 1 ] && ! curl -fs -m 2 -o /dev/null "$URL/health"; then
  ok "SIGTERM stops it: the process that was started is the orchestrator"
  PID=""
else
  bad "still answering on $URL after SIGTERM"
fi

echo "  $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
