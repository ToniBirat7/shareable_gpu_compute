#!/usr/bin/env bash
# A machine given only a code finds its pool through the network's DNS (rung 3
# of `docs/design/ZERO_SETUP.md` 4.2), and sends the code only once a person at
# a terminal has said the pool's four words are the ones they were shown.
#
#   ./tests/integration/test_join_dns.sh
#
# Runs in a network and mount namespace of its own (`unshare -rnm`, no root):
# a DNS server on its 127.0.0.1:53 that holds one `_dscp._tcp` record, made the
# namespace's only resolver by a bind mount over /etc/resolv.conf, and the
# coordinator from the binary that the record names. Nothing outside the
# namespace sees a packet of it.
#
# The coordinator's first start builds its Python environment with pip, which
# needs the network, so it is started once outside on loopback and stopped;
# inside, it starts again from what that left.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TARGET=$(sed -n 's/^target-dir *= *"\(.*\)"/\1/p' worker/.cargo/config.toml)
BIN="${DSCP_WORKER_BIN:-$TARGET/debug/dscp-worker}"
PASS=0
FAIL=0

ok()  { PASS=$((PASS + 1)); printf '  ok    %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf '  FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '%s\n' "$2"; }

# Nothing a developer's shell would lend it.
clean() {
  env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN -u DSCP_WEB_DIR \
      -u DSCP_ORCHESTRATOR -u DSCP_NODE_ID -u DSCP_TIER "$@"
}

if [ "${1:-}" != --inside ]; then
  if [ ! -x "$BIN" ]; then
    echo "  skipped: no $BIN - build the worker first"
    exit 0
  fi
  for tool in curl python3 unshare; do
    command -v "$tool" >/dev/null 2>&1 || { echo "  skipped: no $tool"; exit 0; }
  done
  if ! unshare -rnm true 2>/dev/null; then
    echo "  skipped: this kernel does not give an unprivileged user a namespace"
    exit 0
  fi
  WORK=$(mktemp -d)
  PID=""
  trap '[ -n "$PID" ] && kill "$PID" 2>/dev/null; rm -rf "$WORK"' EXIT
  CACHE="$(d="${DSCP_DATA:-/run/media/tonibirat/New Volume}"; [ -d "$d" ] && echo "$d/dscp/cache" || echo "${XDG_CACHE_HOME:-$HOME/.cache}")/dscp-test-pip"
  mkdir -p "$CACHE" "$WORK/coord"
  ln -s "$CACHE" "$WORK/coord/pip-cache"
  PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( exec env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN -u DSCP_WEB_DIR \
      DSCP_HOME="$WORK/coord" "$BIN" coordinator --host 127.0.0.1 --port "$PORT" ) >> "$WORK/coord.log" 2>&1 &
  PID=$!
  up=0
  for _ in $(seq 1 150); do
    curl -fs -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" && { up=1; break; }
    kill -0 "$PID" 2>/dev/null || break
    sleep 2
  done
  kill -TERM "$PID" 2>/dev/null
  for _ in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || break; sleep 0.5; done
  # Gone before its home is used again or removed.
  kill -KILL "$PID" 2>/dev/null
  wait "$PID" 2>/dev/null
  PID=""
  if [ "$up" != 1 ]; then
    bad "the coordinator did not start outside the namespace" "$(tail -20 "$WORK/coord.log")"
    echo "  $PASS passed, $FAIL failed"
    exit 1
  fi
  clean unshare -rnm "$0" --inside "$WORK" "$BIN"
  exit $?
fi

# Inside the namespace from here.
WORK="$2"
BIN="$3"
H="$WORK/coord"
DNS=""
PID=""
trap 'for p in $PID $DNS; do kill "$p" 2>/dev/null; wait "$p" 2>/dev/null; done' EXIT
ip link set lo up 2>/dev/null || python3 -c '
import fcntl, socket, struct
s = socket.socket()
f = struct.unpack("16sH", fcntl.ioctl(s, 0x8913, struct.pack("16sH", b"lo", 0)))[1]
fcntl.ioctl(s, 0x8914, struct.pack("16sH", b"lo", f | 1))'

# A network whose DNS knows one pool: the search domain lab.example, and in it
# `_dscp._tcp` naming coord.lab.example on the coordinator's port.
cat > "$WORK/dns.py" <<'EOF'
import socket, struct, sys

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("127.0.0.1", 53))
log = open(sys.argv[1], "a", buffering=1)


def name(b, i):
    out = []
    while b[i]:
        out.append(b[i + 1 : i + 1 + b[i]].decode())
        i += b[i] + 1
    return ".".join(out).lower(), i + 1


def enc(n):
    return b"".join(bytes([len(p)]) + p.encode() for p in n.split(".")) + b"\0"


while True:
    q, peer = s.recvfrom(512)
    qn, end = name(q, 12)
    qtype = struct.unpack("!H", q[end : end + 2])[0]
    end += 4
    ans = b""
    if qn == "_dscp._tcp.lab.example" and qtype == 33:
        rd = struct.pack("!HHH", 0, 0, 47615) + enc("coord.lab.example")
        ans = b"\xc0\x0c" + struct.pack("!HHIH", 33, 1, 60, len(rd)) + rd
    elif qn == "coord.lab.example" and qtype == 1:
        ans = b"\xc0\x0c" + struct.pack("!HHIH", 1, 1, 60, 4) + socket.inet_aton("127.0.0.1")
    known = qn in ("_dscp._tcp.lab.example", "coord.lab.example")
    log.write(f"{qn} {qtype}\n")
    flags = 0x8180 if known else 0x8183
    s.sendto(q[:2] + struct.pack("!HHHHH", flags, 1, 1 if ans else 0, 0, 0) + q[12:end] + ans, peer)
EOF

# `dscp join <code>` at a real terminal, answering its question with argv[4].
cat > "$WORK/terminal.py" <<'EOF'
import os, pty, select, signal, sys, time

binary, home, code, answer = sys.argv[1:5]
pid, fd = pty.fork()
if pid == 0:
    os.environ["DSCP_HOME"] = home
    os.execv(binary, [binary, "join", code])
out = b""
answered = False
deadline = time.time() + 90
while True:
    left = deadline - time.time()
    # A join that hangs silently is ended, not waited on for ever.
    if left <= 0 or not select.select([fd], [], [], left)[0]:
        os.kill(pid, signal.SIGKILL)
        out += b"\n[the join was still running after 90 s]"
        break
    try:
        chunk = os.read(fd, 4096)
    except OSError:
        break
    if not chunk:
        break
    out += chunk
    if not answered and b"[y/N]" in out:
        os.write(fd, (answer + "\n").encode())
        answered = True
_, status = os.waitpid(pid, 0)
sys.stdout.write(out.decode(errors="replace").replace("\r\n", "\n"))
sys.exit(os.waitstatus_to_exitcode(status))
EOF

printf 'nameserver 127.0.0.1\nsearch lab.example\noptions ndots:1\n' > "$WORK/resolv.conf"
if ! mount --bind "$WORK/resolv.conf" /etc/resolv.conf 2>/dev/null; then
  echo "  skipped: this kernel does not let the namespace mount over /etc/resolv.conf"
  exit 0
fi
python3 "$WORK/dns.py" "$WORK/dns.log" &
DNS=$!
( exec env DSCP_HOME="$H" "$BIN" coordinator --host 127.0.0.1 --port 47615 ) >> "$WORK/coord.log" 2>&1 &
PID=$!
up=0
for _ in $(seq 1 60); do
  curl -fs -m 2 -o /dev/null http://127.0.0.1:47615/health && { up=1; break; }
  kill -0 "$PID" 2>/dev/null || break
  sleep 1
done
if [ "$up" = 1 ]; then
  ok "in a namespace of its own, the coordinator answers where the record says"
else
  bad "the coordinator did not start in the namespace" "$(tail -20 "$WORK/coord.log")"
  echo "  $PASS passed, $FAIL failed"
  exit 1
fi

invite() { DSCP_HOME="$H" "$BIN" coordinator invite 2>&1; }
code_of() { printf '%s\n' "$1" | sed -n 's/^  dscp join \(GPU-[A-Z0-9-]*\) --at.*/\1/p'; }
words_of() { printf '%s\n' "$1" | sed -n 's/^This pool.s words are "\([^"]*\)".*/\1/p'; }
# A code is good until it expires (one on a projector is how a room joins), so
# whether one was sent shows in the coordinator's access log, not in the code.
sent() { grep -c "POST /api/v1/invites/claim" "$WORK/coord.log"; }
pool_id=$(curl -fs http://127.0.0.1:47615/api/v1/pool | python3 -c 'import json,sys; print(json.load(sys.stdin)["pool_id"])')

# No terminal: nobody to say it is the right pool, so nothing is sent.
inv=$(invite)
code=$(code_of "$inv")
words=$(words_of "$inv")
before=$(sent)
out=$(DSCP_HOME="$WORK/j0" "$BIN" join "$code" < /dev/null 2>&1)
status=$?
if [ "$status" != 0 ] && printf '%s' "$out" | grep -qF "($words) at coord.lab.example:47615" \
    && printf '%s' "$out" | grep -q "Run this in a terminal" && ! printf '%s' "$out" | grep -q "   " \
    && [ ! -f "$WORK/j0/pool.json" ] && [ "$(sent)" = "$before" ]; then
  ok "with no terminal it names the pool DNS found, joins nothing, and the code was never sent"
else
  bad "with no terminal it did not refuse as it should (exit $status, words \"$words\")" "$out"
fi

# A person who does not recognise the words.
inv=$(invite)
code=$(code_of "$inv")
before=$(sent)
out=$(python3 "$WORK/terminal.py" "$BIN" "$WORK/j1" "$code" n 2>&1)
status=$?
if [ "$status" != 0 ] && printf '%s' "$out" | grep -qF "$words" && printf '%s' "$out" | grep -q "not joined" \
    && [ ! -f "$WORK/j1/pool.json" ] && [ "$(sent)" = "$before" ]; then
  ok "answered no at a terminal: not joined, and the code never sent"
else
  bad "a no at the terminal did not stop the join (exit $status)" "$out"
fi

# A person who does.
inv=$(invite)
code=$(code_of "$inv")
before=$(sent)
out=$(python3 "$WORK/terminal.py" "$BIN" "$WORK/j2" "$code" y 2>&1)
status=$?
joined=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pool_id"])' "$WORK/j2/pool.json" 2>/dev/null)
if [ "$status" = 0 ] && printf '%s' "$out" | grep -qF "  $words" && [ -n "$pool_id" ] && [ "$joined" = "$pool_id" ]; then
  ok "answered yes: joined the pool the record named, the words the invitation printed"
else
  bad "a yes at the terminal did not join the pool (exit $status, pool $joined, want $pool_id)" "$out"
fi
node=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["node_id"])' "$WORK/j2/pool.json" 2>/dev/null)
devices=$(curl -fs http://127.0.0.1:47615/api/v1/devices 2>&1)
if [ "$(sent)" -gt "$before" ] && [ -n "$node" ] && printf '%s' "$devices" | grep -qF "\"$node\""; then
  ok "only then was the code sent, and the machine is enrolled as $node"
else
  bad "the yes did not send the code and enrol the machine (claims $before -> $(sent), node $node)" "$devices"
fi
if grep -rqs -e "$code" "$WORK/j2"; then
  bad "the joined machine kept its code" "$(grep -rls -e "$code" "$WORK/j2")"
else
  ok "nothing of the code is left on the machine that joined"
fi
if grep -q "^_dscp._tcp.lab.example 33$" "$WORK/dns.log"; then
  ok "the record was asked for by its name under the network's search domain"
else
  bad "the DNS server was never asked for _dscp._tcp" "$(cat "$WORK/dns.log")"
fi

echo "  $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
