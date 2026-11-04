#!/usr/bin/env bash
# A rootless two-namespace first-contact test over IPv6 link-local.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TARGET="${CARGO_TARGET_DIR:-/run/media/tonibirat/New Volume/dscp/target-codex}"
BIN="${DSCP_WORKER_BIN:-$TARGET/debug/dscp-worker}"
if [ "${1:-}" != --inside ]; then
  [ -x "$BIN" ] || { echo "skipped: build $BIN first"; exit 0; }
  unshare -Urnm true || { echo "skipped: unshare -Urnm is not permitted"; exit 0; }
  WORK=$(mktemp -d)
  trap 'rm -rf "$WORK"' EXIT
  # The namespaces have no internet, so the coordinator's runtime is built
  # here first, from the pip cache `test_join_dns.sh` shares.
  CACHE="$(d="${DSCP_DATA:-/run/media/tonibirat/New Volume}"; [ -d "$d" ] && echo "$d/dscp/cache" || echo "${XDG_CACHE_HOME:-$HOME/.cache}")/dscp-test-pip"
  mkdir -p "$CACHE" "$WORK/a"
  ln -s "$CACHE" "$WORK/a/pip-cache"
  PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( exec env DSCP_HOME="$WORK/a" DSCP_REPO="$(pwd)" DSCP_SKIP_IFACES="$(ls /sys/class/net | paste -sd,)" \
      "$BIN" coordinator --host 127.0.0.1 --port "$PORT" ) >"$WORK/warm.log" 2>&1 &
  WARM=$!
  up=0
  for _ in $(seq 1 150); do
    curl -fs -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" && { up=1; break; }
    kill -0 "$WARM" 2>/dev/null || break
    sleep 2
  done
  kill -TERM "$WARM" 2>/dev/null
  for _ in $(seq 1 20); do kill -0 "$WARM" 2>/dev/null || break; sleep 0.5; done
  kill -KILL "$WARM" 2>/dev/null
  wait "$WARM" 2>/dev/null
  [ "$up" = 1 ] || { echo "FAIL: the coordinator did not start outside the namespace"; tail -20 "$WORK/warm.log"; exit 1; }
  unshare -Urnm "$0" --inside "$WORK" "$BIN"
  exit $?
fi

WORK="$2"
BIN="$3"
HA="$WORK/a"
HB="$WORK/b"
mkdir -p "$HA" "$HB"
PIDS=""
trap 'for p in $PIDS; do kill "$p" 2>/dev/null; wait "$p" 2>/dev/null; done' EXIT
if ! ip link set lo up 2>"$WORK/netns.err"; then
  echo "skipped: network namespace setup: $(cat "$WORK/netns.err")"
  exit 0
fi
unshare -n sleep infinity & A=$!
unshare -n sleep infinity & B=$!
PIDS="$A $B"
sleep 0.2
ip link add a0 type veth peer name b0
ip link set a0 netns "$A"
ip link set b0 netns "$B"
ip link add a1 type veth peer name b1
ip link set a1 netns "$A"
ip link set b1 netns "$B"
for pair in "$A a0 wire0" "$B b0 wire0" "$A a1 air0" "$B b1 air0"; do
  set -- $pair
  nsenter -t "$1" -n ip link set "$2" name "$3"
  nsenter -t "$1" -n ip link set lo up
  nsenter -t "$1" -n ip link set "$3" up
done
# air0 carries each side's default route, which makes it an interface the
# worker uses (not a wire): the mDNS rung asks there, the cable rung never does.
nsenter -t "$A" -n ip addr add 10.9.0.1/24 dev air0
nsenter -t "$B" -n ip addr add 10.9.0.2/24 dev air0
nsenter -t "$A" -n ip route add default via 10.9.0.2 dev air0
nsenter -t "$B" -n ip route add default via 10.9.0.1 dev air0
sleep 2

( exec nsenter -t "$A" -n env DSCP_HOME="$HA" DSCP_REPO="$(pwd)" DSCP_WIRED_IFACES=wire0 \
  "$BIN" coordinator --host 0.0.0.0 --port 47615 ) >"$WORK/coord.log" 2>&1 &
COORD=$!
PIDS="$PIDS $COORD"
ready=0
for _ in $(seq 1 60); do
  nsenter -t "$A" -n curl -fsS -m 1 -o /dev/null http://127.0.0.1:47615/health && { ready=1; break; }
  kill -0 "$COORD" 2>/dev/null || break
  sleep 1
done
[ "$ready" = 1 ] || { echo "coordinator failed:"; tail -20 "$WORK/coord.log"; exit 1; }
invite=$(nsenter -t "$A" -n env DSCP_HOME="$HA" "$BIN" coordinator invite 2>&1)
code=$(printf '%s\n' "$invite" | sed -n 's/^  dscp join \(GPU-[A-Z0-9-]*\) --at.*/\1/p' | head -1)
words=$(printf '%s\n' "$invite" | sed -n 's/^This pool.s words are "\([^"]*\)".*/\1/p' | head -1)
[ -n "$code" ] && [ -n "$words" ] || { echo "$invite"; exit 1; }

join() {
  local home="${2:-$HB}"
  nsenter -t "$B" -n env -u DSCP_ORCHESTRATOR -u DSCP_REPO -u DSCP_ENROLMENT_SECRET \
    -u DSCP_OPERATOR_TOKEN -u DSCP_WEB_DIR DSCP_HOME="$home" DSCP_WIRED_IFACES="${3-wire0}" DSCP_ANSWER="$1" \
    python3 - "$BIN" "$code" <<'PY'
import os, pty, select, sys, time
binary, code = sys.argv[1:]
pid, fd = pty.fork()
if pid == 0:
    os.execv(binary, [binary, "join", code])
out = b""
answered = False
until = time.monotonic() + 30
while time.monotonic() < until:
    if not select.select([fd], [], [], until - time.monotonic())[0]:
        break
    try:
        chunk = os.read(fd, 4096)
    except OSError:
        break
    if not chunk:
        break
    out += chunk
    if not answered and b"[y/N]" in out:
        os.write(fd, (os.environ["DSCP_ANSWER"] + "\n").encode())
        answered = True
_, status = os.waitpid(pid, 0)
sys.stdout.write(out.decode(errors="replace").replace("\r\n", "\n"))
sys.exit(os.waitstatus_to_exitcode(status))
PY
}

before=$(grep -c 'POST /api/v1/invites/claim' "$WORK/coord.log" 2>/dev/null || true)
join n >"$WORK/no.log" 2>&1
no=$?
after=$(grep -c 'POST /api/v1/invites/claim' "$WORK/coord.log" 2>/dev/null || true)
if [ "$no" -eq 0 ] || ! grep -qF "$words" "$WORK/no.log" || [ "$before" != "$after" ] || [ -e "$HB/pool.json" ]; then
  echo "FAIL: no-answer path"; cat "$WORK/no.log"; exit 1
fi
echo "ok: found over the cable; nothing sent before yes"

join y >"$WORK/yes.log" 2>&1
yes=$?
if [ "$yes" -ne 0 ] || ! grep -qF "$words" "$WORK/yes.log" || [ ! -s "$HB/pool.json" ]; then
  echo "FAIL: yes did not join"; cat "$WORK/yes.log"; exit 1
fi
echo "ok: typed yes joined the proven pool"

# S4: the desktop app has no terminal. It asks what the network leads to,
# shows the pool's words, and passes the person's yes as the pool's id.
app() {
  nsenter -t "$B" -n env -u DSCP_ORCHESTRATOR -u DSCP_REPO -u DSCP_ENROLMENT_SECRET \
    -u DSCP_OPERATOR_TOKEN -u DSCP_WEB_DIR DSCP_HOME="$1" DSCP_WIRED_IFACES=wire0 "$BIN" "${@:2}" </dev/null
}
before=$(grep -c 'POST /api/v1/invites/claim' "$WORK/coord.log" 2>/dev/null || true)
seen=$(app "$WORK/app-home" discover --json 2>/dev/null | tail -1)
after=$(grep -c 'POST /api/v1/invites/claim' "$WORK/coord.log" 2>/dev/null || true)
pool_id=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pool_id"])' "$HB/pool.json")
if printf '%s' "$seen" | python3 -c 'import json,sys; v=json.load(sys.stdin); sys.exit(0 if v["found"] and v["pool_id"]==sys.argv[1] and v["words"]==sys.argv[2] and v["source"]=="the cable" else 1)' "$pool_id" "$words" \
    && [ "$before" = "$after" ]; then
  echo "ok: discover names the pool and its words, and sends nothing"
else
  echo "FAIL: discover"; echo "$seen"; exit 1
fi
app "$WORK/app-home" join "$code" --pool 00000000000000000000000000000000 >"$WORK/app-wrong.log" 2>&1
wrong=$?
after2=$(grep -c 'POST /api/v1/invites/claim' "$WORK/coord.log" 2>/dev/null || true)
if [ "$wrong" -ne 0 ] && grep -q "not the one you said yes to" "$WORK/app-wrong.log" && [ "$after2" = "$after" ] \
    && [ ! -e "$WORK/app-home/pool.json" ]; then
  echo "ok: a yes to another pool joins nothing and sends no code"
else
  echo "FAIL: a yes to another pool"; cat "$WORK/app-wrong.log"; exit 1
fi
if app "$WORK/app-home" join "$code" --pool "$pool_id" >"$WORK/app-yes.log" 2>&1 && [ -s "$WORK/app-home/pool.json" ]; then
  echo "ok: with no terminal, the yes given in the app joins the pool it found"
else
  echo "FAIL: joining with the app's yes"; cat "$WORK/app-yes.log"; exit 1
fi

nsenter -t "$B" -n python3 -c 'import socket; s=socket.socket(socket.AF_INET6,socket.SOCK_DGRAM); i=socket.if_nametoindex("air0"); s.setsockopt(socket.IPPROTO_IPV6,socket.IPV6_MULTICAST_IF,i); s.settimeout(.4); s.sendto(b"DSCP-DISCOVER/1 cable",("ff02::1",47615,0,i)); print(s.recvfrom(256)[0])' >"$WORK/air.log" 2>&1
air=$?
if [ "$air" -ne 0 ]; then
  echo "ok: no cable answer on the non-wired interface"
else
  echo "FAIL: coordinator answered on the non-wired interface"
  cat "$WORK/air.log"
  exit 1
fi

join n "$WORK/mdns-home" "" >"$WORK/mdns.log" 2>&1
if grep -q "mDNS found a coordinator" "$WORK/mdns.log" && grep -qF "$words" "$WORK/mdns.log" && [ ! -e "$WORK/mdns-home/pool.json" ]; then
  echo "ok: with no wire, found by mDNS on 5353 and refused on no"
else
  echo "FAIL: mDNS rung"; cat "$WORK/mdns.log"; exit 1
fi

kill -TERM "$COORD" 2>/dev/null || true
wait "$COORD" 2>/dev/null || true

# S16: a network with IPv6 off, or an access point that forwards only IPv4
# multicast. mDNS was asked and answered on ff02::fb alone, so nothing was found.
for ns in "$A" "$B"; do
  nsenter -t "$ns" -n sh -c 'echo 1 > /proc/sys/net/ipv6/conf/air0/disable_ipv6'
done
( exec nsenter -t "$A" -n env DSCP_HOME="$HA" DSCP_REPO="$(pwd)" DSCP_WIRED_IFACES=wire0 \
  "$BIN" coordinator --host 0.0.0.0 --port 47615 ) >"$WORK/coord4.log" 2>&1 &
COORD=$!
PIDS="$PIDS $COORD"
ready=0
for _ in $(seq 1 60); do
  nsenter -t "$A" -n curl -fsS -m 1 -o /dev/null http://127.0.0.1:47615/health && { ready=1; break; }
  kill -0 "$COORD" 2>/dev/null || break
  sleep 1
done
[ "$ready" = 1 ] || { echo "coordinator failed:"; tail -20 "$WORK/coord4.log"; exit 1; }
join n "$WORK/mdns4-home" "" >"$WORK/mdns4.log" 2>&1
if grep -q "mDNS found a coordinator" "$WORK/mdns4.log" && grep -qF "$words" "$WORK/mdns4.log" \
    && [ ! -e "$WORK/mdns4-home/pool.json" ]; then
  echo "ok: with IPv6 off, found by mDNS over IPv4 and refused on no"
else
  echo "FAIL: mDNS over IPv4"; cat "$WORK/mdns4.log"; exit 1
fi
kill -TERM "$COORD" 2>/dev/null || true
wait "$COORD" 2>/dev/null || true
for ns in "$A" "$B"; do
  nsenter -t "$ns" -n sh -c 'echo 0 > /proc/sys/net/ipv6/conf/air0/disable_ipv6'
done

# S3: two laptops and a cable, nothing else. The cable rung found the
# coordinator, but the link it claimed leaves link-local addresses out, so
# joining dialled nothing, and a pool.json with no zone could not be reached.
for ns in "$A" "$B"; do
  nsenter -t "$ns" -n ip link set air0 down
done
( exec nsenter -t "$A" -n env DSCP_HOME="$HA" DSCP_REPO="$(pwd)" DSCP_WIRED_IFACES=wire0 \
  "$BIN" coordinator --host 0.0.0.0 --port 47615 ) >"$WORK/coord5.log" 2>&1 &
COORD=$!
PIDS="$PIDS $COORD"
ready=0
for _ in $(seq 1 60); do
  nsenter -t "$A" -n curl -fsS -m 1 -o /dev/null http://127.0.0.1:47615/health && { ready=1; break; }
  kill -0 "$COORD" 2>/dev/null || break
  sleep 1
done
[ "$ready" = 1 ] || { echo "coordinator failed:"; tail -20 "$WORK/coord5.log"; exit 1; }
invite=$(nsenter -t "$A" -n env DSCP_HOME="$HA" "$BIN" coordinator invite 2>&1)
code=$(printf '%s\n' "$invite" | sed -n 's/^  dscp join \(GPU-[A-Z0-9-]*\) --at.*/\1/p' | head -1)
join y "$WORK/cable-home" >"$WORK/cable.log" 2>&1
cabled=$?
# Kept as the bare link-local address, which the agent scopes through its
# cables, and never by the name only this one process resolved.
if [ "$cabled" -eq 0 ] && grep -qF "$words" "$WORK/cable.log" && grep -q '"https://\[fe80::' "$WORK/cable-home/pool.json" \
    && ! grep -q 'dscp.invalid' "$WORK/cable-home/pool.json"; then
  echo "ok: a cable alone joins the pool it found"
else
  echo "FAIL: joining over a bare cable"; cat "$WORK/cable.log" "$WORK/cable-home/pool.json"; exit 1
fi
node=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["node_id"])' "$WORK/cable-home/pool.json")
( exec nsenter -t "$B" -n env -u DSCP_ORCHESTRATOR -u DSCP_REPO -u DSCP_ENROLMENT_SECRET \
    -u DSCP_OPERATOR_TOKEN -u DSCP_NODE_ID -u DSCP_TIER DSCP_GUARD=0 DSCP_PROVISION=0 \
    DSCP_HOME="$WORK/cable-home" DSCP_WIRED_IFACES=wire0 "$BIN" agent ) >"$WORK/cable-agent.log" 2>&1 &
AGENT=$!
PIDS="$PIDS $AGENT"
seen=0
for _ in $(seq 1 40); do
  nsenter -t "$A" -n curl -fsS -m 2 http://127.0.0.1:47615/api/v1/workers 2>/dev/null | grep -qF "\"$node\"" \
    && { seen=1; break; }
  kill -0 "$AGENT" 2>/dev/null || break
  sleep 1
done
kill -TERM "$AGENT" 2>/dev/null; wait "$AGENT" 2>/dev/null
if [ "$seen" = 1 ]; then
  echo "ok: its agent reaches the pool over the cable alone and registers"
else
  echo "FAIL: the agent did not register over the cable"; tail -15 "$WORK/cable-agent.log"; exit 1
fi
kill -TERM "$COORD" 2>/dev/null || true
wait "$COORD" 2>/dev/null || true
for ns in "$A" "$B"; do
  nsenter -t "$ns" -n ip link set air0 up
done
nsenter -t "$A" -n ip route replace default via 10.9.0.2 dev air0
nsenter -t "$B" -n ip route replace default via 10.9.0.1 dev air0

cat >"$WORK/forged.py" <<'PY'
import http.server, json, socket, struct, sys, threading

log = open(sys.argv[1], "w", buffering=1)
index = socket.if_nametoindex("wire0")
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        log.write("GET " + self.path + "\n")
        body = {"pool_id": "00000000000000000000000000000000", "name": "forged"}
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())
    def do_POST(self):
        log.write("POST " + self.path + "\n")
        self.rfile.read(int(self.headers.get("content-length", "0")))
        body = {"public_key": "00", "signature": "00"}
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())
    def log_message(self, *_):
        pass
class Server(http.server.ThreadingHTTPServer):
    address_family = socket.AF_INET6
http = Server(("::", 47616), Handler)
threading.Thread(target=http.serve_forever, daemon=True).start()
s = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("::", 47615))
s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_JOIN_GROUP,
             struct.pack("@16sI", socket.inet_pton(socket.AF_INET6, "ff02::1"), index))
while True:
    data, peer = s.recvfrom(1500)
    if data == b"DSCP-DISCOVER/1 cable":
        s.sendto(b"DSCP-COORDINATOR/1 47616", peer)
PY
nsenter -t "$A" -n python3 "$WORK/forged.py" "$WORK/forged.log" >"$WORK/forged.out" 2>&1 &
FORGED=$!
PIDS="$PIDS $FORGED"
sleep 0.2
join y "$WORK/forged-home" >"$WORK/forged-join.log" 2>&1
forged=$?
if [ "$forged" -ne 0 ] && grep -q "key is not 32 bytes" "$WORK/forged-join.log" \
    && ! grep -q 'POST /api/v1/invites/claim' "$WORK/forged.log"; then
  echo "ok: forged pool refused before the code was sent"
else
  echo "FAIL: forged coordinator was not refused safely"
  cat "$WORK/forged-join.log" "$WORK/forged.log"
  exit 1
fi

kill "$FORGED" 2>/dev/null; wait "$FORGED" 2>/dev/null
start=$(date +%s%N)
join y "$WORK/silent-home" >"$WORK/silent.log" 2>&1
took=$(( ($(date +%s%N) - start) / 1000000 ))
if grep -q "no coordinator was found" "$WORK/silent.log" && [ "$took" -lt 3000 ]; then
  echo "ok: a silent network costs ${took} ms and names every rung it tried"
else
  echo "FAIL: silent network (${took} ms)"; cat "$WORK/silent.log"; exit 1
fi
