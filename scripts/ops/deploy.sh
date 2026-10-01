#!/usr/bin/env bash
# Put the current build on every machine in the pool, or on the ones named.
#
#   ./scripts/ops/deploy.sh                 # everyone in POOL below
#   ./scripts/ops/deploy.sh node-a node-c
#
# The binary, the trainer and `daemon/` move together, always. They are one
# artefact split across three files: `worker/trainer.py` imports
# `daemon/models/boundary.py` and `daemon/net/`, so a machine with a new trainer
# and an old daemon fails at the first forward pass - minutes in, after the
# model is loaded and the peers have connected. That happened, from a deploy
# that copied the trainer to one machine and the daemon to the other two.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# name:ssh-host:DSCP_HOME   ("-" as host means this machine)
POOL=(
  "node-a:-:/run/media/tonibirat/New Volume/dscp"
  "node-b:biraj-vm-main:\$HOME/dscp"
  "node-c:nworks-second:\$HOME/.dscp"
)

TARGET="x86_64-unknown-linux-gnu"
# Built here rather than found here. `--target` puts the binary under
# `target/<triple>/release/`, while a plain `cargo build --release` puts it under
# `target/release/` - two paths, and this script only ever read the first. So a
# working session that built the ordinary way deployed **yesterday's release**,
# passed its existence check, and put three machines a commit behind on a run
# whose whole point was the new code. Nothing in the output said so.
echo "==> building $TARGET"
(cd worker && cargo build --release --target "$TARGET") || exit 1
BIN=$(cd worker && cargo metadata --format-version 1 --no-deps \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/$TARGET/release/dscp-worker
[ -f "$BIN" ] || { echo "no binary at $BIN after building" >&2; exit 1; }

want=("$@")
for entry in "${POOL[@]}"; do
  IFS=: read -r name host home <<< "$entry"
  if [ ${#want[@]} -gt 0 ] && ! printf '%s\n' "${want[@]}" | grep -qx "$name"; then
    continue
  fi
  echo "==> $name"
  # A running supervisor holds its own binary open, and the copy fails with
  # "Text file busy". Stop it first: it is being replaced either way, and a
  # half-deployed machine is worse than a stopped one.
  if [ "$host" = "-" ]; then
    pgrep -x dscp-worker | xargs -r kill 2>/dev/null || true
  else
    ssh "$host" 'pgrep -x dscp-worker | xargs -r kill 2>/dev/null || true'
  fi
  sleep 1
  if [ "$host" = "-" ]; then
    h=$(eval echo "$home")
    mkdir -p "$h/bin" "$h/repo/worker"
    cp "$BIN" "$h/bin/dscp-worker.new" && mv -f "$h/bin/dscp-worker.new" "$h/bin/dscp-worker"
    cp worker/trainer.py "$h/repo/worker/trainer.py"
    rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' daemon/ "$h/repo/daemon/"
    mkdir -p "$h/repo/scripts/ops"
    cp scripts/ops/orchestrator.py "$h/repo/scripts/ops/orchestrator.py"
  else
    h=$(ssh "$host" "eval echo $home")
    ssh "$host" "mkdir -p $h/bin $h/repo/worker"
    scp -q "$BIN" "$host:$h/bin/dscp-worker.new"
    ssh "$host" "chmod +x $h/bin/dscp-worker.new && mv -f $h/bin/dscp-worker.new $h/bin/dscp-worker"
    rsync -az worker/trainer.py "$host:$h/repo/worker/trainer.py"
    rsync -az --delete --exclude '__pycache__' --exclude '*.pyc' daemon/ "$host:$h/repo/daemon/"
    ssh "$host" "mkdir -p $h/repo/scripts/ops"
    rsync -az scripts/ops/orchestrator.py "$host:$h/repo/scripts/ops/orchestrator.py"
  fi
  echo "    binary + trainer + daemon + orchestrator"
done
echo
echo "Deployed. Restart any running agent: they load the trainer per job, but"
echo "the supervisor itself is only replaced on restart."
