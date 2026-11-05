#!/usr/bin/env bash
# A machine on another version than its pool's aligns itself to the pool's
# release, fetched from the coordinator and checked against the key the binary
# carries (ZERO_SETUP 4.7, D36).
#
#   ./tests/integration/test_align.sh
#
# The debug build plays both versions: the coordinator is told the pool runs
# 9.9.9 and holds a signed "release" that says it is 9.9.9 and runs the build
# for everything else, with a marker in it, so whether the binary was replaced
# is a question with an answer. Started, it is still not 9.9.9, which is the
# case the agent must not loop on. The build itself under the same label is an
# older release passed off as the pool's, which is refused (S23). Then
# `dscp coordinator` itself serves the release it is.
#
# Needs the release signing key: without it nothing here can be signed, and
# the test says so and skips.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TARGET=$(sed -n 's/^target-dir *= *"\(.*\)"/\1/p' worker/.cargo/config.toml)
BIN="${DSCP_WORKER_BIN:-$TARGET/debug/dscp-worker}"
ASSET="dscp-worker-x86_64-unknown-linux"
KEY="${DSCP_SIGNING_KEY:-$HOME/.dscp-signing/release.key}"
PASS=0
FAIL=0

ok()  { PASS=$((PASS + 1)); printf '  ok    %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf '  FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '%s\n' "$2"; }

if [ ! -x "$BIN" ]; then
  echo "  skipped: no $BIN - build the worker first"
  exit 0
fi
if [ ! -f "$KEY" ]; then
  echo "  skipped: no signing key at $KEY, so no release can be made to align to"
  exit 0
fi
for tool in curl openssl python3 uv sha256sum; do
  command -v "$tool" >/dev/null 2>&1 || { echo "  skipped: no $tool"; exit 0; }
done

WORK=$(mktemp -d)
PID=""
trap '[ -n "$PID" ] && kill "$PID" 2>/dev/null; wait 2>/dev/null; chmod -R u+w "$WORK" 2>/dev/null; rm -rf "$WORK"' EXIT
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
URL="http://127.0.0.1:$PORT"

# Nothing from a developer's shell: no checkout, no secrets, no pool.
# An array, not a function, so `exec` can take it.
CLEAN=(env -u DSCP_REPO -u DSCP_TRAINER -u DSCP_ENROLMENT_SECRET -u DSCP_OPERATOR_TOKEN -u DSCP_WEB_DIR
       -u DSCP_NODE_ID -u DSCP_TIER -u DSCP_ALIGNED_TO -u DSCP_ALIGNED_FROM -u DSCP_RELEASE_BASE)
sign() { openssl pkeyutl -sign -inkey "$1" -rawin -in "$2/SHA256SUMS" -out "$2/SHA256SUMS.sig"; }
up() {
  for _ in $(seq 1 150); do
    curl -fs -m 2 -o /dev/null "$1/health" && return 0
    kill -0 "$PID" 2>/dev/null || return 1
    sleep 1
  done
  return 1
}
stop() {
  [ -n "$PID" ] || return 0
  kill -TERM "$PID" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 0.5; done
  PID=""
}

# ── the pool's release, held by its coordinator ──────────────────────────────
mkdir -p "$WORK/mirror" "$WORK/orch"
cat > "$WORK/mirror/$ASSET" <<WRAP
#!/bin/sh
# the pool release marker
[ "\$1" = version ] && { echo "dscp-worker 9.9.9"; exit 0; }
exec "$BIN" "\$@"
WRAP
chmod +x "$WORK/mirror/$ASSET"
( cd "$WORK/mirror" && sha256sum "$ASSET" > SHA256SUMS )
sign "$KEY" "$WORK/mirror"

( exec "${CLEAN[@]}" DSCP_POOL_VERSION=9.9.9 DSCP_RELEASE_DIR="$WORK/mirror" \
    uv run -q scripts/ops/orchestrator.py --host 127.0.0.1 --port "$PORT" --db "$WORK/orch/orchestrator.db" ) \
    > "$WORK/orch.log" 2>&1 &
PID=$!
if ! up "$URL"; then
  bad "the coordinator never answered" "$(tail -20 "$WORK/orch.log")"
  echo "  $PASS passed, $FAIL failed"
  exit 1
fi

if curl -fs -m 5 "$URL/api/v1/release/SHA256SUMS" | cmp -s - "$WORK/mirror/SHA256SUMS" \
    && curl -fs -m 5 "$URL/api/v1/release/$ASSET" | cmp -s - "$WORK/mirror/$ASSET"; then
  ok "the coordinator serves the release it holds: the signed list and the asset it names"
else
  bad "the release is not served as held"
fi
codes=""
for name in "..%2Forchestrator.db" "orchestrator.db" "nothing"; do
  codes="$codes $(curl -s -m 5 -o /dev/null -w '%{http_code}' "$URL/api/v1/release/$name")"
done
if [ "$codes" = " 404 404 404" ]; then
  ok "and nothing else: not a path out of its folder, not a file the list does not name"
else
  bad "the release route served what it should not" "$codes"
fi

# agent <label>: a fresh install of the build, started against the pool.
agent() {
  rm -rf "$WORK/install" "$WORK/home"
  mkdir -p "$WORK/install" "$WORK/home"
  cp "$BIN" "$WORK/install/dscp-worker"
  ( cd "$WORK/install" && "${CLEAN[@]}" DSCP_HOME="$WORK/home" DSCP_ORCHESTRATOR="$URL" DSCP_NODE_ID=old-pc \
      DSCP_GUARD=0 DSCP_PROVISION=0 "$@" timeout 120 ./dscp-worker agent ) > "$WORK/agent.log" 2>&1
}
replaced() { grep -q "the pool release marker" "$WORK/install/dscp-worker"; }
litter() { ls -A "$WORK/install" | grep -E '^\.(staging|old)-' ; }

# ── a machine on another version aligns, once ───────────────────────────────
agent env DSCP_ALIGN=1
starts=$(grep -c "=== dscp-worker agent ===" "$WORK/agent.log")
if replaced && [ -x "$WORK/install/dscp-worker" ] && [ -z "$(litter)" ] \
    && grep -q "the pool runs 9.9.9; aligning this machine to it" "$WORK/agent.log" \
    && grep -q "aligned to 9.9.9; starting again as it" "$WORK/agent.log" && [ "$starts" = 2 ]; then
  ok "a machine on another version replaces itself with the pool's release and starts again as it"
else
  bad "the machine did not align" "starts: $starts, litter: $(litter)
$(tail -15 "$WORK/agent.log")"
fi
if grep -q "aligned to the pool's release once already and still not 9.9.9" "$WORK/agent.log" \
    && [ "$(grep -c "aligning this machine to it" "$WORK/agent.log")" = 1 ]; then
  ok "a release that is still not the pool's version is not fetched again and again"
else
  bad "the agent looped on a release that did not change its version" "$(tail -8 "$WORK/agent.log")"
fi
if cmp -s "$WORK/home/release/SHA256SUMS" "$WORK/mirror/SHA256SUMS" \
    && cmp -s "$WORK/home/release/SHA256SUMS.sig" "$WORK/mirror/SHA256SUMS.sig"; then
  ok "it keeps the signed list it was installed by, to pass the release on if it coordinates"
else
  bad "the signed list was not kept" "$(ls -la "$WORK/home/release" 2>&1)"
fi

# ── and refuses an older release passed off as the pool's (S23) ─────────────
# Signed and named by the list, so the signature and the digest pass; what
# it says it is does not.
cp -r "$WORK/mirror" "$WORK/pool-release"
cp "$BIN" "$WORK/mirror/$ASSET"
printf '\n# the pool release marker\n' >> "$WORK/mirror/$ASSET"
( cd "$WORK/mirror" && sha256sum "$ASSET" > SHA256SUMS )
sign "$KEY" "$WORK/mirror"
agent env DSCP_ALIGN=1
if ! replaced && [ -z "$(litter)" ] \
    && grep -q "could not align to 9.9.9: the release offered as 9.9.9 is $("$BIN" version | cut -d' ' -f2)" "$WORK/agent.log"; then
  ok "a signed release that is not the version the pool runs is refused, and the binary is left as it was"
else
  bad "an older signed release was taken as the pool's" "$(tail -8 "$WORK/agent.log")"
fi
cp "$WORK/pool-release/"* "$WORK/mirror/"

# ── and refuses what the key does not vouch for ─────────────────────────────
cp "$WORK/mirror/SHA256SUMS.sig" "$WORK/good.sig"
openssl genpkey -algorithm ed25519 -out "$WORK/other.key" 2>/dev/null
sign "$WORK/other.key" "$WORK/mirror"
agent env DSCP_ALIGN=1
if ! replaced && [ -z "$(litter)" ] \
    && grep -q "could not align to 9.9.9: signature does not match this binary's release key" "$WORK/agent.log"; then
  ok "a release signed by another key is refused, and the binary is left as it was"
else
  bad "a release under another key was not refused" "$(tail -8 "$WORK/agent.log")"
fi
cp "$WORK/good.sig" "$WORK/mirror/SHA256SUMS.sig"
cp "$WORK/mirror/$ASSET" "$WORK/good.bin"
printf 'not the release\n' > "$WORK/mirror/$ASSET"
agent env DSCP_ALIGN=1
if ! replaced && [ -z "$(litter)" ] && grep -q "could not align to 9.9.9: digest mismatch" "$WORK/agent.log"; then
  ok "an asset changed under a good signature is refused, and nothing is left beside the binary"
else
  bad "an altered asset was not refused" "$(tail -8 "$WORK/agent.log")"
fi
cp "$WORK/good.bin" "$WORK/mirror/$ASSET"

# A build of one's own does not overwrite itself unless told to.
agent
if ! replaced && grep -q "not aligning to 9.9.9 by itself: this is a build of its own" "$WORK/agent.log"; then
  ok "a build of one's own is not replaced by the pool's release unless told to"
else
  bad "a development build aligned by itself" "$(tail -8 "$WORK/agent.log")"
fi

# ── a package's binary, in a folder only an administrator writes (S8) ───────
# A `.deb` puts it in /usr/bin and an installer in Program Files. Staging
# beside it was refused, the agent ended, and after every upgrade of the pool
# its person could only fetch a new package by hand. The release goes to this
# user's own copy instead, and the agent starts again as that.
packaged() {
  rm -rf "$WORK/install" "$WORK/home"
  mkdir -p "$WORK/install" "$WORK/home"
  cp "$BIN" "$WORK/install/dscp-worker"
  chmod 555 "$WORK/install"
}
started() { grep -c "=== dscp-worker agent ===" "$WORK/agent.log"; }
own="$WORK/home/bin/dscp-worker"
packaged
( cd "$WORK/install" && "${CLEAN[@]}" DSCP_HOME="$WORK/home" DSCP_ORCHESTRATOR="$URL" DSCP_NODE_ID=old-pc \
    DSCP_GUARD=0 DSCP_PROVISION=0 DSCP_ALIGN=1 timeout 120 ./dscp-worker agent ) > "$WORK/agent.log" 2>&1
if cmp -s "$WORK/install/dscp-worker" "$BIN" && [ -x "$own" ] && grep -q "the pool release marker" "$own" \
    && [ "$(ls -A "$WORK/home/bin")" = dscp-worker ] \
    && grep -q "aligned to 9.9.9; starting again as it" "$WORK/agent.log" && [ "$(started)" = 2 ]; then
  ok "a binary in a folder only an administrator writes aligns into this user's own copy, and starts again as it"
else
  bad "a packaged binary did not align" "starts: $(started); bin: $(ls -A "$WORK/home/bin" 2>&1)
$(tail -10 "$WORK/agent.log")"
fi
# Started from the package again, as a unit or the app would: that copy is
# the pool's release already, so it is started, not fetched again.
( cd "$WORK/install" && "${CLEAN[@]}" DSCP_HOME="$WORK/home" DSCP_ORCHESTRATOR="$URL" DSCP_NODE_ID=old-pc \
    DSCP_GUARD=0 DSCP_PROVISION=0 DSCP_ALIGN=1 timeout 120 ./dscp-worker agent ) > "$WORK/agent.log" 2>&1
if grep -q "the pool's release is already at $own" "$WORK/agent.log" && ! grep -q "signature ok" "$WORK/agent.log" \
    && [ "$(started)" = 2 ]; then
  ok "started from the package again, it goes to that copy without fetching it again"
else
  bad "the user's own copy was not used" "$(tail -10 "$WORK/agent.log")"
fi
chmod 755 "$WORK/install"
stop

# ── a machine already in the pool, when its coordinator comes back newer ─────
# What `coordinator upgrade` does to every machine: the pool it joined enforced
# nothing, the one that answers next knows nobody and runs 9.9.9. The agent is
# idle and polling, and it is the poll that is told first.
RUN=0
orch() {
  RUN=$((RUN + 1))
  ( exec "${CLEAN[@]}" "$@" uv run -q scripts/ops/orchestrator.py --host 127.0.0.1 --port "$PORT" \
      --db "$WORK/orch/again-$RUN.db" ) > "$WORK/orch.log" 2>&1 &
  PID=$!
  up "$URL"
}
orch DSCP_POOL_VERSION=
rm -rf "$WORK/install" "$WORK/home"
mkdir -p "$WORK/install" "$WORK/home"
cp "$BIN" "$WORK/install/dscp-worker"
( cd "$WORK/install" && "${CLEAN[@]}" DSCP_HOME="$WORK/home" DSCP_ORCHESTRATOR="$URL" DSCP_NODE_ID=old-pc \
    DSCP_GUARD=0 DSCP_PROVISION=0 DSCP_ALIGN=1 timeout 120 ./dscp-worker agent ) > "$WORK/agent.log" 2>&1 &
AGENT=$!
for _ in $(seq 1 60); do grep -q "heartbeating every" "$WORK/agent.log" && break; sleep 0.5; done
stop
orch DSCP_POOL_VERSION=9.9.9 DSCP_RELEASE_DIR="$WORK/mirror"
for _ in $(seq 1 80); do grep -q "starting again as it" "$WORK/agent.log" && break; sleep 0.5; done
if replaced && grep -q "orchestrator forgot us; registering again" "$WORK/agent.log" \
    && grep -q "aligned to 9.9.9; starting again as it" "$WORK/agent.log"; then
  ok "a machine in the pool aligns when its coordinator comes back on another version, without a person"
else
  bad "the machine in the pool did not align" "$(tail -12 "$WORK/agent.log")"
fi
kill "$AGENT" 2>/dev/null
wait "$AGENT" 2>/dev/null
stop

# ── `dscp coordinator` holds the release it is ──────────────────────────────
# Its own binary, under a signed list that names it, kept where `upgrade`
# keeps one.
mkdir -p "$WORK/coord/release" "$WORK/coord/bin"
cp "$BIN" "$WORK/coord/bin/dscp-worker"
( cd "$WORK/coord/bin" && sha256sum dscp-worker | sed "s/dscp-worker\$/$ASSET/" > "$WORK/coord/release/SHA256SUMS" )
sign "$KEY" "$WORK/coord/release"
CACHE="$(d="${DSCP_DATA:-/run/media/tonibirat/New Volume}"; [ -d "$d" ] && echo "$d/dscp/cache" || echo "${XDG_CACHE_HOME:-$HOME/.cache}")/dscp-test-pip"
mkdir -p "$CACHE"
ln -s "$CACHE" "$WORK/coord/pip-cache"
( cd "$WORK" && exec "${CLEAN[@]}" DSCP_HOME="$WORK/coord" "$WORK/coord/bin/dscp-worker" coordinator \
    --host 127.0.0.1 --port "$PORT" ) > "$WORK/coord.log" 2>&1 &
PID=$!
if up "$URL" && grep -q "release  : .* held for machines on another version" "$WORK/coord.log" \
    && curl -fs -m 10 "$URL/api/v1/release/$ASSET" | cmp -s - "$BIN" \
    && curl -fs -m 5 "$URL/api/v1/release/SHA256SUMS.sig" | cmp -s - "$WORK/coord/release/SHA256SUMS.sig"; then
  ok "\`dscp coordinator\` serves the release it is, under the list that signed it"
else
  bad "the coordinator does not hold its own release" "$(grep "release  :" "$WORK/coord.log"; tail -5 "$WORK/coord.log")"
fi
stop
# And a list that does not name it is not served as if it did.
printf 'aa11  %s\n' "$ASSET" > "$WORK/coord/release/SHA256SUMS"
sign "$KEY" "$WORK/coord/release"
( cd "$WORK" && exec "${CLEAN[@]}" DSCP_HOME="$WORK/coord" "$WORK/coord/bin/dscp-worker" coordinator \
    --host 127.0.0.1 --port "$PORT" ) > "$WORK/coord.log" 2>&1 &
PID=$!
if up "$URL" && grep -q "release  : not held" "$WORK/coord.log" \
    && [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$URL/api/v1/release/SHA256SUMS")" = 404 ]; then
  ok "a signed list that names another binary is not served as this one's release"
else
  bad "a coordinator served a release that is not itself" "$(grep "release  :" "$WORK/coord.log")"
fi

# ── `dscp coordinator upgrade`: the verified release in, the coordinator told ─
# A copy of the binary stands for the installed one, since `upgrade` replaces
# the file it runs from, and the release is the signed one made above. No
# systemd for it to reach: a user bus nobody has is how this test keeps from
# restarting a unit that is somebody's.
mkdir -p "$WORK/none" "$WORK/inst"
( cd "$WORK/mirror" && exec python3 -m http.server "$((PORT + 5))" --bind 127.0.0.1 ) > "$WORK/mirror.log" 2>&1 &
MIRROR=$!
sleep 1
cp "$BIN" "$WORK/inst/dscp-worker"
out=$("${CLEAN[@]}" XDG_RUNTIME_DIR="$WORK/none" DSCP_HOME="$WORK/coord" DSCP_RELEASE_BASE="http://127.0.0.1:$((PORT + 5))" \
      "$WORK/inst/dscp-worker" coordinator upgrade 2>&1)
if cmp -s "$WORK/inst/dscp-worker" "$WORK/mirror/$ASSET" \
    && printf '%s' "$out" | grep -q "with 0 jobs running" \
    && printf '%s' "$out" | grep -q "was not restarted, so it still runs the old version"; then
  ok "\`coordinator upgrade\` installs the signed release, says what was running, and says a coordinator started by hand is the person's to restart"
else
  bad "coordinator upgrade did not do what it says" "$out"
fi
stop
cp "$BIN" "$WORK/inst/dscp-worker"
out=$("${CLEAN[@]}" XDG_RUNTIME_DIR="$WORK/none" DSCP_HOME="$WORK/coord" DSCP_RELEASE_BASE="http://127.0.0.1:$((PORT + 5))" \
      "$WORK/inst/dscp-worker" coordinator upgrade 2>&1)
if printf '%s' "$out" | grep -q "No coordinator answered here and no matching unit was restarted"; then
  ok "and with no coordinator running it says the next start runs the new version"
else
  bad "coordinator upgrade said nothing true about a coordinator that is not running" "$out"
fi
# A release nobody signed is refused and the installed binary is left alone.
cp "$BIN" "$WORK/inst/dscp-worker"
printf 'tampered' >> "$WORK/mirror/$ASSET"
out=$("${CLEAN[@]}" XDG_RUNTIME_DIR="$WORK/none" DSCP_HOME="$WORK/coord" DSCP_RELEASE_BASE="http://127.0.0.1:$((PORT + 5))" \
      "$WORK/inst/dscp-worker" coordinator upgrade 2>&1)
if cmp -s "$WORK/inst/dscp-worker" "$BIN" && ! printf '%s' "$out" | grep -q "restarted"; then
  ok "a release whose bytes the signed list does not name is refused, and nothing is restarted"
else
  bad "coordinator upgrade took a release the signature does not cover" "$out"
fi
kill -TERM "$MIRROR" 2>/dev/null; wait "$MIRROR" 2>/dev/null

echo "  $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
