#!/usr/bin/env bash
# A machine with nothing on it becomes a coordinator from the binary alone, and
# a second one joins it from a link (D36).
#
#   ./tests/integration/test_coordinator.sh
#
# The wiped-machine half of `docs/design/ZERO_SETUP.md`'s test: an empty
# `DSCP_HOME`, no checkout on the path, no secrets in the environment, and one
# command. What has to come out is an orchestrator that is not open (it made
# its own secrets), that serves the web page from the same port when the build
# carries one, and that stops when told to. Then a second empty home joins with
# `dscp join <link>`: no address typed, nothing secret left on it, the tier its
# invitation chose, and back by its own key after the coordinator restarts.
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
AGENT=""
trap 'for p in $AGENT $PID; do kill "$p" 2>/dev/null; done; rm -rf "$WORK"' EXIT
CACHE="$(d="${DSCP_DATA:-/run/media/tonibirat/New Volume}"; [ -d "$d" ] && echo "$d/dscp/cache" || echo "${XDG_CACHE_HOME:-$HOME/.cache}")/dscp-test-pip"
mkdir -p "$CACHE" "$WORK/home"
ln -s "$CACHE" "$WORK/home/pip-cache"
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
URL="http://127.0.0.1:$PORT"

# Nothing a developer's shell would lend it: no checkout, no secrets, no pages.
clean() {
  env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
      -u DSCP_WEB_DIR DSCP_HOME="$WORK/home" "$@"
}

# A second machine: its own empty home, and nothing in its environment that
# says where a pool is.
joiner() {
  env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
      -u DSCP_ORCHESTRATOR -u DSCP_NODE_ID -u DSCP_TIER DSCP_HOME="$WORK/$1" "${@:2}"
}

# `exec`, so the process waited on and signalled below is the coordinator and
# not a shell around it: without it SIGTERM stopped the shell, the check passed,
# and every run left an orchestrator behind.
start() {
  ( cd "$WORK" && exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET \
      -u DSCP_OPERATOR_TOKEN -u DSCP_WEB_DIR DSCP_HOME="$WORK/home" \
      "$BIN" coordinator --host 127.0.0.1 --port "$PORT" ) >> "$WORK/log" 2>&1 &
  PID=$!
  up=0
  for _ in $(seq 1 150); do
    curl -fs -m 2 -o /dev/null "$URL/health" && { up=1; break; }
    kill -0 "$PID" 2>/dev/null || break
    sleep 2
  done
}
stop() {
  kill -TERM "$PID"
  gone=0
  for _ in $(seq 1 20); do
    kill -0 "$PID" 2>/dev/null || { gone=1; break; }
    sleep 0.5
  done
}
api() { curl -fs -m 5 "$URL/api/v1$1"; }
# A field of the API's JSON, through a Python expression over `d`.
field() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)" 2>/dev/null; }

start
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
# Every route that takes no argument, asked once. The coordinator runs on the
# few packages the binary installs for it, not on a checkout's environment, and
# a route that imports one it was not given answers 500 only when it is called:
# `/endpoints` did, from every coordinator the binary started, until it was.
broken=$(curl -fs -m 5 "$URL/openapi.json" | python3 -c '
import json, sys, urllib.request, urllib.error
base, token = sys.argv[1], sys.argv[2]
for path, verbs in sorted(json.load(sys.stdin)["paths"].items()):
    if "get" not in verbs or "{" in path or path.endswith("/events"):
        continue
    req = urllib.request.Request(base + path, headers={"authorization": "Bearer " + token})
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except urllib.error.HTTPError as e:
        if e.code >= 500:
            print(path, e.code)
    except Exception as e:
        print(path, e)
' "$URL" "$token")
if [ -z "$broken" ]; then
  ok "no route fails for want of a package the binary did not install"
else
  bad "routes that fail on the coordinator's own runtime:" "$broken"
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
  for path in fleet jobs runs runs/view me me/device join ledger chat; do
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
command -v node >/dev/null 2>&1 || BROWSER=""
if grep -q "web page : not in this build" "$WORK/log" || [ -z "$BROWSER" ]; then
  echo "  note  no page in this build, or no Chromium or Node here; the page was not opened in a browser"
else
  shot() {  # the DOM once it holds $2, or after $3 ms; the page keeps a stream open, so no virtual time
    timeout 60 node tests/integration/dom.mjs "$BROWSER" "$WORK/profile" "$1" "${2:-}" "${3:-8000}"
  }
  dom=$(shot "$URL/fleet/" "No workers have joined")
  if printf '%s' "$dom" | grep -q "No workers have joined"; then
    ok "in a browser, the page reads the pool from the port it was served on"
  else
    bad "the fleet page did not show the pool" "$(printf '%s' "$dom" | grep -o 'Cannot reach the coordinator[^<]*' | head -1)"
  fi
  shot "$URL/#operator=$token" "" 3000 >/dev/null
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

# ── a key for one person, for the served models (Q4) ─────────────────────────
v1() { curl -s -o /dev/null -w '%{http_code}' ${1:+-H "authorization: Bearer $1"} "http://127.0.0.1:$PORT/v1/models"; }
made=$(clean "$BIN" coordinator key add asha --daily-tokens 5000 2>&1)
pkey=$(printf '%s\n' "$made" | sed -n 's/^  \(dscp-[A-Za-z0-9_-]*\)$/\1/p')
kid=$(printf '%s\n' "$made" | sed -n 's/.*key revoke \([0-9a-f]*\)$/\1/p')
if [ -n "$pkey" ] && [ -n "$kid" ] && [ "$(v1 "$pkey")" = 200 ] && [ "$(v1)" = 401 ]; then
  ok "\`coordinator key add\` makes a key that opens /v1, which nothing opens without one"
else
  bad "a person's key did not open /v1" "$made / with:$(v1 "$pkey") without:$(v1)"
fi
if [ "$(curl -s -o /dev/null -w '%{http_code}' -H "authorization: Bearer $pkey" "http://127.0.0.1:$PORT/api/v1/keys")" = 401 ] \
   && ! grep -arqs -e "$pkey" "$WORK/home" "$WORK/log"; then
  ok "it opens nothing else, and is in neither the database nor the log"
else
  bad "a person's key reached past /v1, or was written down"
fi
listed=$(clean "$BIN" coordinator key list 2>&1)
gone=$(clean "$BIN" coordinator key revoke "$kid" 2>&1)
if printf '%s' "$listed" | grep -q "asha.*of 5000" && [ "$(v1 "$pkey")" = 401 ]; then
  ok "\`key list\` shows whose it is and the day's limit; revoked, it is refused at once"
else
  bad "the key was not listed, or still worked after revoke" "$listed / $gone / $(v1 "$pkey")"
fi

# ── a second machine joins from a link ───────────────────────────────────────
devices() { api /devices | field '[(x["node_id"], x["tier"]) for x in d["devices"]]'; }
has_worker() { api /workers | field '[(w["node_id"], w["tier"]) for w in d["workers"]]' | grep -qF "$1"; }

inv=$(clean "$BIN" coordinator invite 2>&1)
jlink=$(printf '%s\n' "$inv" | sed -n 's/^  dscp join \(http[^ ]*\)$/\1/p')
invitation=${jlink##*,t=}
invitation=${invitation%%,*}
SEALED=$((PORT + 1))
case "$jlink" in
  "http://127.0.0.1:$PORT/join#dscp1,"*"a=127.0.0.1,"*)
    ok "\`coordinator invite\` prints a link to the one address this coordinator answers on" ;;
  *) bad "\`coordinator invite\` printed no usable link" "$inv" ;;
esac
# What a machine that found the pool through DNS shows its person (rung 3).
words=$(api /pool | field 'd["words"]')
if [ "$(printf '%s' "$words" | wc -w)" = 4 ] && printf '%s\n' "$inv" | grep -qF "This pool's words are \"$words\""; then
  ok "it prints the pool's four words, the ones \`GET /pool\` gives ($words)"
else
  bad "\`coordinator invite\` did not print the pool's words" "$words / $inv"
fi
# At a terminal, the same link as a QR code that a camera reads back; piped,
# as above, no code at all.
if command -v zbarimg >/dev/null 2>&1; then
  cat > "$WORK/qr.py" <<'EOF'
import os, pty, re, subprocess, sys

pid, fd = pty.fork()
if pid == 0:
    os.execv(sys.argv[1], sys.argv[1:])
out = b""
while True:
    try:
        chunk = os.read(fd, 4096)
    except OSError:
        break
    if not chunk:
        break
    out += chunk
os.waitpid(pid, 0)
text = out.decode().replace("\r\n", "\n")
link = re.search(r"^  dscp join (http\S+)$", text, re.M)
# Half blocks back into pixels, eight to a module: a filled half is light.
rows = [r for r in text.split("\n") if r and set(r) <= set(" █▀▄") and r.strip()]
px = []
for r in rows:
    px.append([0 if c in "█▀" else 1 for c in r])
    px.append([0 if c in "█▄" else 1 for c in r])
pbm = os.path.join(os.path.dirname(sys.argv[0]), "qr.pbm")
with open(pbm, "w") as f:
    f.write(f"P1\n{len(px[0]) * 8 if px else 0} {len(px) * 8}\n")
    for row in px:
        f.write((" ".join(str(v) for v in row for _ in range(8)) + "\n") * 8)
read = subprocess.run(["zbarimg", "-q", "--raw", pbm], capture_output=True, text=True).stdout.strip()
print("same" if link and read == link.group(1) else f"link {link and link.group(1)}\nread {read}\n{text}")
EOF
  qr=$(DSCP_HOME="$WORK/home" python3 "$WORK/qr.py" "$BIN" coordinator invite 2>&1)
  if [ "$qr" = same ] && ! printf '%s' "$inv" | grep -q "█"; then
    ok "at a terminal it shows the link as a QR code a camera reads back"
  else
    bad "the QR code at a terminal did not read back as the link" "$qr"
  fi
fi

# Opened in a browser, on a machine that may have nothing installed yet.
if ! grep -q "web page : not in this build" "$WORK/log" && [ -n "$BROWSER" ]; then
  dom=$(shot "$jlink" "You have been invited")
  # The command is built from the invitation's fields and quoted, never the
  # page's own URL, whose fragment could carry `;` or `$` into a shell (U48).
  if printf '%s' "$dom" | grep -q "dscp join 'dscp1,p=[0-9a-f]*,o=$PORT,a=127.0.0.1,t=" \
     && printf '%s' "$dom" | grep -q "You have been invited"; then
    ok "opened in a browser, the link is a page that says how to join with it"
  else
    bad "the join link did not open as an invitation" "$(printf '%s' "$dom" | grep -o '<h1[^>]*>[^<]*' | head -1)"
  fi
fi

# Unquoted, as somebody pastes it.
if out=$(joiner home2 "$BIN" join $jlink --name lab-pc 2>&1) && [ -f "$WORK/home2/pool.json" ]; then
  ok "\`dscp join <link>\` in an empty home: no address typed"
else
  bad "the second machine could not join" "$out"
fi
# Sealed (4.15). The link names the port the pool answers on over TLS with
# its own key, and a machine that reads it there says nothing in the clear:
# not its invitation, and later not its token.
case "$jlink" in *",s=$SEALED") seals=1 ;; *) seals=0 ;; esac
kept=$(python3 -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1])).get("sealed", [])))' "$WORK/home2/pool.json" 2>/dev/null)
if [ "$seals" = 1 ] && printf '%s' "$out" | grep -q "https://127.0.0.1:$SEALED: it is the pool in the link" \
    && [ "$kept" = "https://127.0.0.1:$SEALED" ] && ! printf '%s' "$out" | grep -q "http://"; then
  ok "it joined over TLS checked against the pool's own key, and keeps to that"
else
  bad "the join was not sealed" "link: $jlink
kept: $kept
$out"
fi
if grep -rqs -e "$invitation" -e "$token" "$WORK/home2"; then
  bad "the joined machine kept something secret" "$(grep -rls -e "$invitation" -e "$token" "$WORK/home2")"
else
  ok "nothing secret is left on it: not the invitation, not a token"
fi
# The same folders on every machine, since any of them may coordinate (D37).
tree=$(joiner home2 "$BIN" storage --json 2>&1)
if printf '%s' "$tree" | python3 -c '
import json, os, stat, sys
r = json.load(sys.stdin)
want = {"identity", "models", "datasets", "adapters", "data", "coordinator", "backups", "snapshots", "runtime", "src", "logs", "tmp"}
have = {f["name"] for f in r["folders"]}
assert want <= have, want - have
assert all(os.path.isdir(os.path.join(r["root"], n)) for n in want)
assert r["total_bytes"] == sum(f["bytes"] for f in r["folders"])
for private in ("identity", "data", "coordinator", "backups"):
    assert stat.S_IMODE(os.stat(os.path.join(r["root"], private)).st_mode) == 0o700, private
'; then
  ok "it has the whole folder tree, and \`dscp storage\` accounts for it"
else
  bad "the joined machine's folders are not the tree" "$tree"
fi
# Clearing gives back what can be had again, and a key is not that.
echo scratch > "$WORK/home2/logs/old.log"
kept=$(joiner home2 "$BIN" storage clear identity 2>&1)
cleared=$(joiner home2 "$BIN" storage clear logs 2>&1)
if printf '%s' "$kept" | grep -q "cannot be had again" && [ -s "$WORK/home2/identity/device.key" ] \
    && [ ! -e "$WORK/home2/logs/old.log" ] && [ -d "$WORK/home2/logs" ]; then
  ok "\`dscp storage clear\` empties the logs and refuses the key"
else
  bad "clearing did the wrong thing" "$kept / $cleared"
fi
if [ "$(devices)" = "[('lab-pc', 2)]" ]; then
  ok "the pool knows it by its key, as a contributor"
else
  bad "the pool's devices are not the one that joined" "$(devices)"
fi

forged=$(printf '%s' "$jlink" | sed 's/p=[0-9a-f]\{32\}/p=00000000000000000000000000000000/')
if out=$(joiner home3 "$BIN" join "$forged" 2>&1) || [ -f "$WORK/home3/pool.json" ]; then
  bad "a link naming another pool was joined" "$out"
elif printf '%s' "$out" | grep -q "different pool"; then
  ok "a link that names another pool is refused: the coordinator has to prove its key"
else
  bad "a link naming another pool failed for some other reason" "$out"
fi

# A machine that joined before its pool was sealed holds plain addresses only.
# The first time its agent finds the pool saying it answers sealed, it moves,
# writes that down, and registers over TLS.
if out=$(joiner home5 "$BIN" join "${jlink%,s=*}" --name early-pc 2>&1) \
    && ! grep -qs sealed "$WORK/home5/pool.json"; then
  ( exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
      -u DSCP_ORCHESTRATOR -u DSCP_NODE_ID -u DSCP_TIER DSCP_GUARD=0 DSCP_PROVISION=0 DSCP_HOME="$WORK/home5" \
      "$BIN" agent ) > "$WORK/agent5.log" 2>&1 &
  EARLY=$!
  moved=0
  for _ in $(seq 1 30); do
    has_worker "('early-pc', 2)" && grep -qs "\"https://127.0.0.1:$SEALED\"" "$WORK/home5/pool.json" \
      && { moved=1; break; }
    sleep 1
  done
  # And says which key it pinned, which the desktop app reads the pool with.
  pool_id=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pool_id"])' "$WORK/home5/pool.json" 2>/dev/null)
  said=""
  for _ in $(seq 1 15); do
    said=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pin", ""))' "$WORK/home5/status.json" 2>/dev/null)
    [ -n "$pool_id" ] && [ "$said" = "$pool_id" ] && break
    sleep 1
  done
  kill -TERM "$EARLY" 2>/dev/null; wait "$EARLY" 2>/dev/null
  if [ "$moved" = 1 ]; then
    ok "a machine that joined in the clear moves to the sealed port by itself, and stays"
  else
    bad "a plainly joined machine did not move to the sealed port" "$(cat "$WORK/home5/pool.json"; tail -8 "$WORK/agent5.log")"
  fi
  if [ -n "$pool_id" ] && [ "$said" = "$pool_id" ]; then
    ok "its status names the key it pinned, the pool's own"
  else
    bad "the status does not name the pool's key as pinned" "pool $pool_id, status pin '$said'"
  fi
else
  bad "a link with no sealed port could not be joined in the clear" "$out"
fi

# The anchor's invitation, by its code, on a machine with the same name.
inv=$(clean "$BIN" coordinator invite --anchor --hours 1 2>&1)
code=$(printf '%s\n' "$inv" | sed -n 's/^  dscp join \(GPU-[A-Z0-9-]*\) --at .*/\1/p')
at=$(printf '%s\n' "$inv" | sed -n 's/^  dscp join GPU-[A-Z0-9-]* --at \(.*\)$/\1/p')
out=$(joiner home3 "$BIN" join "$code" --at "$at" --name lab-pc 2>&1)
second=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["node_id"])' "$WORK/home3/pool.json" 2>/dev/null)
case "$second" in
  lab-pc-????)
    if devices | grep -qF "('$second', 1)"; then
      ok "a code joins too: as the anchor its invitation named, under a name nobody else holds ($second)"
    else
      bad "the second machine is not an anchor called $second" "$(devices)"
    fi ;;
  *) bad "joining by code with a name already taken did not work" "$out" ;;
esac

if out=$(joiner home4 "$BIN" agent 2>&1); then
  bad "an agent that joined nothing started anyway" "$out"
elif printf '%s' "$out" | grep -q "dscp join <link>"; then
  ok "an agent that has joined nothing says how to join, and stops"
else
  bad "an agent with no pool failed without saying what to do" "$out"
fi

# The agent, told nothing: no address, no secret, no tier. Guards off so that
# what is on this machine's GPU does not decide what the test sees. It shares
# the first's wheels and not its Python, which it is to fetch from its pool.
mkdir -p "$CACHE/http-v2" "$WORK/home2/pip-cache"
ln -sfn "$CACHE/http-v2" "$WORK/home2/pip-cache/http-v2"
( exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
    -u DSCP_ORCHESTRATOR -u DSCP_NODE_ID -u DSCP_TIER DSCP_GUARD=0 DSCP_PROVISION=0 DSCP_HOME="$WORK/home2" \
    "$BIN" agent ) > "$WORK/agent.log" 2>&1 &
AGENT=$!
seen=0
for _ in $(seq 1 30); do has_worker "('lab-pc', 2)" && { seen=1; break; }; sleep 1; done
if [ "$seen" = 1 ]; then
  ok "its agent registers with its own key, at the tier the pool has for it"
else
  bad "the joined agent never registered" "$(tail -15 "$WORK/agent.log")"
fi

# A machine with two cards runs a worker for each (O15): the second card's
# block of ports is 30 higher, so it neither meets the first's nor needs another
# firewall rule than its own. A stand-in `nvidia-smi` that knows card 1 only.
mkdir -p "$WORK/smi"
cat > "$WORK/smi/nvidia-smi" <<'SMI'
#!/bin/sh
case "$*" in
  *--query-gpu=index*) echo 1 ;;
  *--query-gpu=name*) echo "Stand-in Card, 8000, 8000, 8.6, GPU-standin-card-1" ;;
esac
exit 0
SMI
chmod +x "$WORK/smi/nvidia-smi"
cardlink=$(clean "$BIN" coordinator invite 2>&1 | sed -n 's/^  dscp join \(http[^ ]*\)$/\1/p')
mkdir -p "$WORK/home6/pip-cache"
ln -sfn "$CACHE/http-v2" "$WORK/home6/pip-cache/http-v2"
cardenv() { joiner home6 env PATH="$WORK/smi:$PATH" DSCP_GPU=1 DSCP_GUARD=0 DSCP_PROVISION=0 "$@"; }
if cardenv "$BIN" join "$cardlink" > "$WORK/card-join.log" 2>&1; then
  ( exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
      -u DSCP_ORCHESTRATOR -u DSCP_NODE_ID -u DSCP_TIER DSCP_HOME="$WORK/home6" PATH="$WORK/smi:$PATH" \
      DSCP_GPU=1 DSCP_GUARD=0 DSCP_PROVISION=0 "$BIN" agent ) > "$WORK/agent-card.log" 2>&1 &
  CARD=$!
  cport=""
  for _ in $(seq 1 30); do
    cport=$(api /workers | field '[w["port"] for w in d["workers"] if "-gpu1" in w["node_id"]][0]' 2>/dev/null)
    [ -n "$cport" ] && break
    sleep 1
  done
  probing=$(python3 -c 'import socket,sys
s=socket.socket(); s.settimeout(2)
try: s.connect(("127.0.0.1",47629)); print("open")
except OSError: print("shut")' )
  if [ "$cport" = 47630 ] && [ "$probing" = open ]; then
    ok "the second card's worker is called for its card, registers a data port 30 higher, and answers probes there"
  else
    bad "the second card did not take its own block of ports" "data port '$cport', probe port $probing
$(cat "$WORK/card-join.log"; tail -8 "$WORK/agent-card.log")"
  fi
  kill -TERM "$CARD" 2>/dev/null; wait "$CARD" 2>/dev/null
else
  bad "a machine told its card could not join" "$(cat "$WORK/card-join.log")"
fi

# Every machine holds the pool's state, because any of them may have to stand
# in (D37): a copy from the coordinator, whole, numbered, and without the join
# codes a holder of a copy should not have.
held=0
for _ in $(seq 1 20); do [ -f "$WORK/home2/data/replica/replica.json" ] && { held=1; break; }; sleep 0.5; done
copy=$(python3 - "$WORK/home2/data/replica" <<'PY' 2>&1
import json, sqlite3, sys
d = sys.argv[1]
note = json.load(open(f"{d}/replica.json"))
db = sqlite3.connect(f"file:{d}/orchestrator.db?mode=ro", uri=True)
print(db.execute("PRAGMA quick_check").fetchone()[0],
      note["term"], note["seq"] >= 1,
      "lab-pc" in [r[0] for r in db.execute("SELECT node_id FROM devices")],
      db.execute("SELECT COUNT(*) FROM pairings").fetchone()[0],
      dict(db.execute("SELECT key, value FROM pool_state"))["seq"] == note["seq"])
PY
)
if [ "$held" = 1 ] && [ "$copy" = "ok 1 True True 0 True" ]; then
  ok "the machine holds a whole, numbered copy of the pool's state"
else
  bad "the joined machine holds no usable copy of the pool's state" "$copy
$(grep -i "state" "$WORK/agent.log" | tail -3)"
fi

# And who else is in the pool, each with its key and what ranks it, so that it
# can say where it stands if the coordinator went.
listed=$(python3 -c 'import json,sys; r=json.load(open(sys.argv[1]))["roster"]; print(sorted((e["node_id"], len(e["public_key"])) for e in r if e["node_id"] == "lab-pc"))' "$WORK/home2/data/replica/roster.json" 2>&1)
stands=$(joiner home2 "$BIN" status 2>&1 | grep -c "stand in")
if [ "$listed" = "[('lab-pc', 64)]" ] && [ "$stands" = 1 ]; then
  ok "it holds the roster, and says where it stands if the coordinator went"
else
  bad "no roster, or no word on standing in" "$listed
$(joiner home2 "$BIN" status 2>&1 | tail -4)"
fi

# One version per pool. The coordinator is this binary, so the agent above is
# at its version and the pool says so; a machine at another is refused at the
# door with the command, not left to fail mid-job as a frame nobody can read.
ver=$(sed -n 's/^version *= *"\(.*\)"/\1/p' worker/Cargo.toml | head -1)
shows=$(api /workers | field '[w["version"] for w in d["workers"] if w["node_id"] == "lab-pc"]')
if [ -n "$ver" ] && [ "$shows" = "['$ver']" ]; then
  ok "the pool shows the version its machine runs ($ver)"
else
  bad "the pool does not show the agent's version" "binary: $ver, pool: $shows"
fi
enrol=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["enrolment_secret"])' "$SECRETS")
old=$(curl -s -m 5 -w '\n%{http_code}' -X POST -H "authorization: Bearer $enrol" \
  -H 'content-type: application/json' "$URL/api/v1/workers/register" \
  -d '{"node_id":"old-pc","tier":1,"vram_free_gb":8,"vram_total_gb":8,"tflops":0,"version":"0.0.1"}')
if [ "$(printf '%s' "$old" | tail -1)" = 409 ] && printf '%s' "$old" | grep -q "dscp upgrade v$ver" \
    && ! has_worker "('old-pc', 1)"; then
  ok "a machine at another version is refused, and told the command"
else
  bad "another version was not refused with the fix" "$old"
fi

# The owner's certificate for the page (4.15): two files in the coordinator's
# folder, taken up at the next start, which is the restart just below.
HAVE_PAGE=0
if command -v openssl >/dev/null 2>&1 && mkdir -p "$WORK/home/coordinator" \
    && openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 2 \
         -subj "/CN=pool.test.example" -addext "subjectAltName=DNS:pool.test.example,IP:127.0.0.1" \
         -keyout "$WORK/home/coordinator/page-key.pem" -out "$WORK/home/coordinator/page-cert.pem" 2>/dev/null; then
  chmod 600 "$WORK/home/coordinator/page-key.pem"
  HAVE_PAGE=1
fi

# A restart voids every token and forgets every worker. The invitation is not
# on the machine and no secret ever was: its key has to be enough.
#
# While the coordinator is away the machine says so, in the catalogue's words
# (`daemon/problems.json`), in its status file and under `dscp status`; when it
# is back the sentence is gone. One heartbeat is how long that takes to notice.
# `disk-low` is left out: it says how full the disk running this test is, and
# under 5 GB free it joined every list below and failed checks that had
# nothing to do with it (verify.sh at 3.8 GB free, 2026-11-09).
wrong() { python3 -c 'import json,sys; print(" ".join(p["code"] for p in json.load(open(sys.argv[1])).get("problems", []) if p["code"] != "disk-low"))' "$WORK/home2/status.json" 2>/dev/null; }
stop
said=0
for _ in $(seq 1 50); do [ "$(wrong)" = pool-unreachable ] && { said=1; break; }; sleep 1; done
shown=$(joiner home2 "$BIN" status 2>&1)
if [ "$said" = 1 ] && printf '%s' "$shown" | grep -q "^The pool is not answering. This machine keeps trying"; then
  ok "with the coordinator away, the machine says so and \`dscp status\` prints the sentence"
else
  bad "a machine whose pool is gone did not say so" "problems: $(wrong)"
fi
start
seen=0
if [ "$up" = 1 ]; then
  for _ in $(seq 1 75); do has_worker "('lab-pc', 2)" && { seen=1; break; }; sleep 1; done
fi
if [ "$seen" = 1 ]; then
  ok "after the coordinator restarts it comes back by itself"
else
  bad "the agent did not come back after a restart" "$(tail -15 "$WORK/agent.log")"
fi
if [ "$HAVE_PAGE" = 1 ]; then
  PAGE=$((PORT + 2))
  page=$(curl -fs -m 5 --cacert "$WORK/home/coordinator/page-cert.pem" "https://127.0.0.1:$PAGE/health" 2>&1)
  owner_link=$(clean "$BIN" coordinator link 2>&1 | sed 's/#operator=.*/#operator=<hidden>/')
  if [ -n "$page" ] && printf '%s' "$owner_link" | grep -qF "https://pool.test.example:$PAGE/#operator=<hidden>"; then
    ok "a certificate the owner put in the coordinator's folder serves the page over HTTPS, and the owner's link names it"
  else
    bad "the owner's certificate is not serving the page" "$page
$owner_link
$(grep -i "page certificate" "$WORK/log" | tail -3)"
  fi
else
  echo "  skipped: no openssl, so no owner certificate to try"
fi
gone=0
for _ in $(seq 1 45); do [ -z "$(wrong)" ] && { gone=1; break; }; sleep 1; done
if [ "$gone" = 1 ] && [ "$(api /workers | field '[w["problems"] for w in d["workers"] if w["node_id"] == "lab-pc"]')" = "[[]]" ]; then
  ok "and once it is back, nothing is wrong: on the machine and on the pool's list"
else
  bad "the problem outlived the outage" "machine: $(wrong); pool: $(api /workers | field '[w["problems"] for w in d["workers"]]')"
fi

# Refused for good (4.15). Evicting revokes a token and the machine's key buys
# another within a heartbeat; this has to hold against the key, on a machine
# that is running and will keep asking, and has to be said on that machine.
out=$(clean "$BIN" coordinator refuse lab-pc left the lab 2>&1)
said=0
for _ in $(seq 1 60); do [ "$(wrong)" = device-refused ] && { said=1; break; }; sleep 1; done
shown=$(joiner home2 "$BIN" status 2>&1)
if [ "$said" = 1 ] && ! has_worker "('lab-pc', 2)" \
    && printf '%s' "$shown" | grep -q "^The owner of this pool has refused this machine" \
    && printf '%s' "$shown" | grep -q "dscp coordinator admit lab-pc"; then
  ok "\`coordinator refuse\` puts a running machine out, and the machine says who to ask"
else
  bad "a refused machine was not put out and told" "refuse: $out
problems: $(wrong)
$(tail -8 "$WORK/agent.log")"
fi
sleep 12
if ! has_worker "('lab-pc', 2)" && [ "$(wrong)" = device-refused ]; then
  ok "and it stays out: its key buys nothing while it is refused"
else
  bad "a refused machine got back in" "problems: $(wrong); $(devices)"
fi
if out=$(clean "$BIN" coordinator refuse nobody-here 2>&1); then
  bad "refusing a machine the pool never saw was accepted" "$out"
else
  ok "a name the pool does not know is said to be one"
fi
out=$(clean "$BIN" coordinator admit lab-pc 2>&1)
kill -0 "$AGENT" 2>/dev/null || {
  ( exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
      -u DSCP_ORCHESTRATOR -u DSCP_NODE_ID -u DSCP_TIER DSCP_GUARD=0 DSCP_PROVISION=0 DSCP_HOME="$WORK/home2" \
      "$BIN" agent ) >> "$WORK/agent.log" 2>&1 &
  AGENT=$!
}
back=0
for _ in $(seq 1 75); do has_worker "('lab-pc', 2)" && [ -z "$(wrong)" ] && { back=1; break; }; sleep 1; done
if [ "$back" = 1 ]; then
  ok "\`coordinator admit\` lets it back, and the sentence goes"
else
  bad "an admitted machine did not come back" "admit: $out
problems: $(wrong)
$(tail -8 "$WORK/agent.log")"
fi

# A job that ended while its machine was off leaves nothing there for good
# (W15b): a stage hears of a cancel only in a reply to its progress, so the
# agent asks the pool at start. A job the pool does not know keeps its files,
# which may be another pool's.
kill "$AGENT" 2>/dev/null; wait "$AGENT" 2>/dev/null
OVER=$(python3 -c 'import json,sys; print(json.dumps({"model_name": "SmolLM2-135M", "config": json.load(open(sys.argv[1])), "dtype": "bfloat16", "seq_len": 256}))' \
    tests/fixtures/configs/smollm2-135m.json \
  | curl -s -m 10 -X POST -H "authorization: Bearer $token" -H 'content-type: application/json' --data-binary @- "$URL/api/v1/jobs" \
  | field 'd["job_id"] if "job_id" in d else d["detail"]["job"]["job_id"]')
curl -s -m 5 -o /dev/null -X DELETE -H "authorization: Bearer $token" "$URL/api/v1/jobs/$OVER"
over=$(curl -s -m 5 "$URL/api/v1/jobs/$OVER?outputs=false" | field 'd["state"]')
mkdir -p "$WORK/home2/adapters"
for f in "$OVER-stage0.global-3.safetensors" "$OVER-stage0.rng.json" "$OVER-resume.safetensors" feedbeef0000-stage1.rng.json; do
  printf x > "$WORK/home2/adapters/$f"
done
( exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
    -u DSCP_ORCHESTRATOR -u DSCP_NODE_ID -u DSCP_TIER DSCP_GUARD=0 DSCP_PROVISION=0 DSCP_HOME="$WORK/home2" \
    "$BIN" agent ) >> "$WORK/agent.log" 2>&1 &
AGENT=$!
for _ in $(seq 1 30); do grep -q "what $OVER left here" "$WORK/agent.log" && break; sleep 1; done
left=$(ls "$WORK/home2/adapters")
if [ "$left" = feedbeef0000-stage1.rng.json ]; then
  ok "what a job $over while its machine was off left there is cleared at the agent's start, and another pool's stays"
else
  bad "an ended job's files outlived it ($over)" "left: $left
$(tail -6 "$WORK/agent.log")"
fi

out=$(XDG_CONFIG_HOME="$WORK/cfg2" joiner home2 "$BIN" service install --no-start 2>&1)
unit="$WORK/cfg2/systemd/user/dscp-worker.service"
if grep -qs "ExecStart=\"$BIN\" agent$" "$unit" && [ "$(grep -c '^Environment=' "$unit")" = 1 ]; then
  ok "\`service install\` writes a worker unit with nothing in it but where its home is"
else
  bad "the worker's unit was not written as expected" "$out"
fi
if command -v systemd-analyze >/dev/null 2>&1 && [ -f "$unit" ]; then
  if out=$(systemd-analyze --user verify "$unit" 2>&1); then
    ok "and systemd accepts it"
  else
    bad "systemd-analyze rejects the worker's unit" "$out"
  fi
fi
if out=$(XDG_CONFIG_HOME="$WORK/cfg4" joiner home4 "$BIN" service install --no-start 2>&1); then
  bad "a worker unit was installed on a machine that joined nothing" "$out"
else
  ok "a machine that joined nothing is told to join first"
fi

# The pool's word that this machine may stand in for it (D37): given once it
# has said, at a heartbeat, what it holds and what room it has, and kept with
# the roster the pool signed. Without both it could take nothing over.
word() { python3 -c '
import json, sys
held = json.load(open(sys.argv[1]))
mine = [e for e in held["roster"] if e["node_id"] == "lab-pc"]
print("may_coordinate" in mine[0], mine[0]["id"] in held["word"]["ids"], len(held["word"]["signature"]))' \
  "$WORK/home2/data/replica/roster.json" 2>&1; }
# The word comes with a heartbeat, every 30 s, once the copy and the room are said.
given() { [ "$(word)" = "True True 128" ] && joiner home2 "$BIN" status 2>&1 | grep -q "The pool has said it may"; }
for _ in $(seq 1 180); do given && break; sleep 1; done
if given; then
  ok "the pool says the machine may stand in, and signs who is in the pool"
else
  bad "the machine holds no word from the pool that it may stand in" "$(word)
$(joiner home2 "$BIN" status 2>&1 | tail -3)"
fi

# And with the word, while the pool answers, it builds the coordinator's
# environment, so that taking over needs no network the outage may have taken.
ahead=0
for _ in $(seq 1 240); do grep -q "could coordinate its pool without the network" "$WORK/agent.log" && { ahead=1; break; }; sleep 1; done
if [ "$ahead" = 1 ] && [ -x "$WORK/home2/coordinator/venv/bin/python3" ] \
    && grep -q "fetching Python [0-9.]* from the pool" "$WORK/agent.log" && ! grep -q "from GitHub" "$WORK/agent.log"; then
  ok "a machine that may coordinate builds the coordinator's environment ahead, on the Python its pool holds"
else
  bad "the coordinator's environment was not built ahead" "$(grep -i "runtime\|coordinat\|python" "$WORK/agent.log" | tail -6)"
fi

kill -TERM "$AGENT"
left=0
for _ in $(seq 1 30); do kill -0 "$AGENT" 2>/dev/null || { left=1; break; }; sleep 0.5; done
if [ "$left" = 1 ] && grep -q "detached" "$WORK/agent.log"; then
  ok "SIGTERM stops the agent, and it says goodbye first"
  AGENT=""
else
  bad "the agent did not leave cleanly" "$(tail -8 "$WORK/agent.log")"
fi

# A pool that has a coordinator has nothing to take over (D37).
if out=$(joiner home2 "$BIN" coordinator takeover --host 127.0.0.1 2>&1); then
  bad "a machine took over a pool whose coordinator was answering" "$out"
elif printf '%s' "$out" | grep -q "is being coordinated"; then
  ok "a pool whose coordinator answers is not taken over"
else
  bad "the takeover was refused for some other reason" "$out"
fi
POOL_ID=$(api /pool | field 'd["pool_id"]')

# Running again, so that it is there when the coordinator goes.
( cd "$WORK" && exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
    -u DSCP_WEB_DIR -u DSCP_ORCHESTRATOR -u DSCP_NODE_ID -u DSCP_TIER DSCP_GUARD=0 DSCP_PROVISION=0 DSCP_HOME="$WORK/home2" \
    "$BIN" agent ) > "$WORK/agent-vote.log" 2>&1 &
AGENT=$!
for _ in $(seq 1 30); do has_worker "('lab-pc', 2)" && break; sleep 1; done

# ── it stops when told ───────────────────────────────────────────────────────
stop
if [ "$gone" = 1 ] && ! curl -fs -m 2 -o /dev/null "$URL/health"; then
  ok "SIGTERM stops it: the process that was started is the orchestrator"
  PID=""
else
  bad "still answering on $URL after SIGTERM"
fi

# ── and the pool does not stop with it (D37) ─────────────────────────────────
# The coordinator is gone for good. Nobody tells the machine that joined: its
# heartbeats go unanswered, after three it stands on the pool's port, and one
# later it votes. It is the whole roster, so its own ballot is a majority.
PID=""
# While it stands and before anybody has voted, anyone may ask and only a
# machine of the pool may vote.
stands=0
for _ in $(seq 1 130); do grep -q "stands to coordinate it at term 2" "$WORK/agent-vote.log" && { stands=1; break; }; sleep 1; done
junk=$(curl -s -m 5 -o /dev/null -w '%{http_code}' -X POST -H 'content-type: application/json' \
  -d '{"ballot": {"term": 2, "candidate": "x", "voter": "y", "voter_key": "00", "signature": "00"}}' \
  "$URL/api/v1/pool/ballot")
stood=$(api /pool/candidate | field '(d["term"], d["votes"], d["of"], d["elected"], d["candidate"]["statement"]["device_id"] == d["candidate"]["roster"]["ids"][0])')
if [ "$stands" = 1 ] && [ "$junk" = 409 ] && [ "$stood" = "(2, 0, 1, False, True)" ]; then
  ok "left alone, the machine notices the silence and stands on the pool's port; a ballot nobody signed counts for nothing"
else
  bad "the machine did not stand, or took a ballot nobody signed" "candidate: $stood, junk ballot: $junk
$(tail -8 "$WORK/agent-vote.log")"
fi
# Nobody says it should coordinate. Its own ballot elects it, and it starts
# the coordinator itself: on its own key, at the next term, on the pool's port.
up=0
for _ in $(seq 1 200); do
  grep -q "started the pool's coordinator" "$WORK/agent-vote.log" && curl -fs -m 2 -o /dev/null "$URL/health" && { up=1; break; }
  kill -0 "$AGENT" 2>/dev/null || break
  sleep 2
done
PID=$(ps -o pid= --ppid "$AGENT" 2>/dev/null | head -1 | tr -d ' ')
cast=$(python3 -c 'import json,sys; b=json.load(open(sys.argv[1])); print(b["term"], len(b["candidate"]))' "$WORK/home2/data/replica/ballot.json" 2>&1)
said=$(api /pool | field '(d["pool_id"], d["term"])')
if [ "$up" = 1 ] && [ -n "$PID" ] && [ "$said" = "('$POOL_ID', 2)" ] && [ "$cast" = "2 32" ] \
    && grep -q "elected: 1 of 1" "$WORK/agent-vote.log"; then
  ok "elected by its own ballot, it takes the pool over by itself and answers as the pool at the next term"
else
  bad "the elected machine did not start coordinating by itself" "pool: $said, ballot: $cast, coordinator pid: $PID
$(tail -15 "$WORK/agent-vote.log")
$(python3 -c 'import json,sys; [print({k: e.get(k) for k in ("node_id", "dialable", "free_gb", "replica")}, "may_coordinate" in e) for e in json.load(open(sys.argv[1]))["roster"]]' "$WORK/home2/data/replica/roster.json" 2>&1)"
fi
counted=$(api /pool/claim | python3 -c '
import json, sys
c = json.load(sys.stdin)["claim"]
print(c["term"], len(c["ballots"]), len(c["roster"]["ids"]), c["ballots"][0]["voter"] == c["statement"]["device_id"])' 2>&1)
if [ "$counted" = "2 1 1 True" ]; then
  ok "it shows the pool's word, the roster the pool signed and the ballot it was elected by"
else
  bad "the stand-in shows no claim a machine could count" "$counted"
fi
# The agent that voted goes where the pool went, and is not restarted to: its
# token is void and the address and the key are new, so it comes back by its
# own key, over TLS on the key the claim names.
back=0
for _ in $(seq 1 90); do has_worker "('lab-pc', 2)" && { back=1; break; }; sleep 1; done
followed=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("term"))' "$WORK/home2/pool.json" 2>&1)
if [ "$back" = 1 ] && [ "$followed" = 2 ] && kill -0 "$AGENT" 2>/dev/null \
    && grep -q "following the pool to https://127.0.0.1:$SEALED" "$WORK/agent-vote.log"; then
  ok "the same agent follows the coordinator it started, sealed, without a restart"
else
  bad "the running agent did not follow the stand-in" "term in pool.json: $followed
$(tail -12 "$WORK/agent-vote.log")"
fi
# Stopped by hand it leaves the coordinator it started running, and the one
# started below finds it there.
kill -TERM "$AGENT" 2>/dev/null
for _ in $(seq 1 30); do kill -0 "$AGENT" 2>/dev/null || break; sleep 0.5; done
AGENT=""
if printf '%s' "$(devices)" | grep -q "lab-pc" \
    && [ -f "$WORK/home2/coordinator/secrets.json" ] && [ ! -f "$WORK/home2/coordinator/pool.key" ]; then
  ok "it knows every machine the pool knew, and holds no key of the pool's"
else
  bad "the stand-in lost the pool's machines, or holds a pool key" "$(devices)"
fi
if out=$(joiner home2 "$BIN" coordinator invite 2>&1); then
  bad "a stand-in handed out an invitation" "$out"
elif printf '%s' "$out" | grep -q "only that one can invite"; then
  ok "it invites nobody, and says who can"
else
  bad "the invitation was refused for some other reason" "$out"
fi
# Its own agent finds it: not at the address it joined by a key it can no
# longer check, but by the claim, counted against the pool's id.
( exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
    -u DSCP_ORCHESTRATOR -u DSCP_NODE_ID -u DSCP_TIER DSCP_GUARD=0 DSCP_PROVISION=0 DSCP_HOME="$WORK/home2" \
    "$BIN" agent ) >> "$WORK/agent2.log" 2>&1 &
AGENT=$!
back=0
for _ in $(seq 1 75); do has_worker "('lab-pc', 2)" && { back=1; break; }; sleep 1; done
followed=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("term"))' "$WORK/home2/pool.json" 2>&1)
if [ "$back" = 1 ] && [ "$followed" = 2 ] && grep -q "in place of the machine that made it" "$WORK/agent2.log"; then
  ok "its agent follows it by the claim, sealed on the key the claim names"
else
  bad "the agent did not follow the stand-in" "term in pool.json: $followed
$(tail -12 "$WORK/agent2.log")"
fi
# The machine that made the pool comes back. It still holds the pool's key,
# and the pool has a coordinator its machines chose: it asks them before it
# serves, says who coordinates, and does not start.
out=$(cd "$WORK" && env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
    -u DSCP_WEB_DIR DSCP_HOME="$WORK/home" timeout 120 "$BIN" coordinator --host 127.0.0.1 --port "$PORT" 2>&1)
code=$?
if [ "$code" = 3 ] && printf '%s' "$out" | grep -q "since term 2, chosen by 1 of 1 of its machines" \
    && [ "$(api /pool | field 'd["term"]')" = 2 ]; then
  ok "the machine that made the pool returns, finds it has moved on, and does not coordinate it"
else
  bad "the returning coordinator did not stand aside" "exit $code
$(printf '%s' "$out" | tail -8)"
fi
# A job the stand-in took in, with a file the maker also has from before the
# takeover. The rows name it by name: the maker's copy is the past. (Refused,
# with no lab machine here, and kept: a finished job's files come back too.)
stoken=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["operator_token"])' "$WORK/home2/coordinator/secrets.json")
JOB=$(python3 -c 'import json,sys; print(json.dumps({"model_name": "SmolLM2-135M", "config": json.load(open(sys.argv[1])), "dtype": "bfloat16", "seq_len": 256}))' \
    tests/fixtures/configs/smollm2-135m.json \
  | curl -s -m 10 -X POST -H "authorization: Bearer $stoken" -H 'content-type: application/json' --data-binary @- "$URL/api/v1/jobs" \
  | field 'd["detail"]["job"]["job_id"]')
mkdir -p "$WORK/home2/data/shards/$JOB" "$WORK/home/data/shards/$JOB"
head -c 3000000 /dev/urandom > "$WORK/home2/data/shards/$JOB/global-weights.safetensors"
printf 'from before the takeover' > "$WORK/home/data/shards/$JOB/global-weights.safetensors"
# Until a person there takes it back. The stand-in's state comes back sealed
# to the pool's key, with every job file it holds, it stops, and the maker
# coordinates at the next term on the pool's own key. The machine that voted
# goes where the pool went.
follow_log_start=$(wc -c < "$WORK/agent2.log")
( cd "$WORK" && exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN \
    -u DSCP_WEB_DIR DSCP_HOME="$WORK/home" "$BIN" coordinator reclaim --host 127.0.0.1 --port "$PORT" ) \
    >> "$WORK/reclaim.log" 2>&1 &
MAKER=$!
back=0
for _ in $(seq 1 60); do
  [ "$(api /pool | field '(d["term"], d["claim"] if "claim" in d else None)')" = "(3, None)" ] && { back=1; break; }
  sleep 2
done
claim=$(api /pool/claim | field 'd["claim"]')
gone=0
for _ in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || { gone=1; break; }; sleep 0.5; done
if [ "$back" = 1 ] && [ "$claim" = None ] && [ "$gone" = 1 ] && grep -q "taken back, at term 3" "$WORK/reclaim.log" \
    && [ -f "$WORK/home2/coordinator/claim.json.handed" ] && printf '%s' "$(devices)" | grep -q "lab-pc"; then
  ok "\`coordinator reclaim\`: the maker takes its pool back with the stand-in's state, and the stand-in stops"
else
  bad "the pool was not taken back" "pool: $(api /pool | field '(d["term"])'), claim: $claim, stand-in gone: $gone
$(tail -8 "$WORK/reclaim.log")
$(tail -6 "$WORK/agent2.log")
$(find "$WORK/home2/coordinator" "$WORK/home2/data" -maxdepth 1 -name '*.handed' -o -maxdepth 1 -name 'claim.json')"
fi
PID=$MAKER
state=$(api "/jobs/$JOB" | field 'd["state"]')
if [ -n "$JOB" ] && cmp -s "$WORK/home/data/shards/$JOB/global-weights.safetensors" "$WORK/home2/data/shards/$JOB/global-weights.safetensors" \
    && grep -q "fetched $JOB/global-weights.safetensors (3000000 bytes)" "$WORK/reclaim.log" \
    && [ ! -e "$WORK/home2/data/handover" ] && [ ! -e "$WORK/home/data/shards.reclaim" ]; then
  ok "the stand-in's job files come back with it, sealed, in place of the maker's from before"
else
  bad "the maker did not get the stand-in's job files" "job: $JOB ($state)
$(find "$WORK/home/data" "$WORK/home2/data" -path '*shards*' -o -path '*handover*' 2>/dev/null | head -20)"
fi
# And the machine that was the stand-in, whose agent never stopped, follows the
# pool back to it: its coordinator is silent, the pool's key answers at a later
# term, and it registers there by its own key.
home=0
for _ in $(seq 1 180); do
  tail -c +$((follow_log_start + 1)) "$WORK/agent2.log" | grep -q "following the pool to https://127.0.0.1:$SEALED" \
    && has_worker "('lab-pc', 2)" && { home=1; break; }
  sleep 1
done
followed=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("term"))' "$WORK/home2/pool.json" 2>&1)
if [ "$home" = 1 ] && [ "$(api /pool | field 'd["term"]')" = 3 ] && [ "$followed" = 3 ] && kill -0 "$AGENT" 2>/dev/null; then
  ok "the stand-in's own agent follows the pool back to the machine that made it"
else
  bad "the stand-in's agent did not follow the pool back" "$(tail -10 "$WORK/agent2.log")"
fi
kill -TERM "$AGENT" 2>/dev/null
for _ in $(seq 1 30); do kill -0 "$AGENT" 2>/dev/null || break; sleep 0.5; done
AGENT=""
stop
PID=""

echo "  $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
