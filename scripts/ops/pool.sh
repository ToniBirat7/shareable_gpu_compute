#!/usr/bin/env bash
# Start or stop the whole pool: orchestrator on the anchor, an agent everywhere.
#
#   ./scripts/ops/pool.sh up [db-name]
#   ./scripts/ops/pool.sh down
#   ./scripts/ops/pool.sh status
#
# Node C is the anchor because it is the only machine every peer can dial - see
# reference/GOTCHAS.md for the measured matrix. That is also why it hosts both
# pipeline boundaries.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

ANCHOR_HOST=nworks-second
ANCHOR_ADDR=192.168.10.233
ORCH="http://$ANCHOR_ADDR:8000"

# name:ssh-host:home:tier:extra-env
#
# `extra-env` is per-machine because the guards are about the machine, not the
# job. node-a is a laptop RTX 3060: on a full-weight run it settles at 85 C
# drawing 104 W, which is `DEFAULT_TEMP_C` exactly, so D18 yields and the group
# is dropped mid-run. 89 leaves the card 4 C of working headroom and still stops
# it well short of the ~93 C at which the hardware protects itself. Its power
# limit cannot be capped instead - `nvidia-smi -pl` needs root, and the part runs
# on Dynamic Boost above its own 80 W default anyway.
#
# Set here rather than typed at each launch, because a thermal setting that has
# to be remembered is one that will be forgotten, and forgetting it looks like a
# machine dying halfway through every multi-group run.
POOL=(
  "node-a:-:/run/media/tonibirat/New Volume/dscp:1:DSCP_GUARD_TEMP_C=89"
  "node-b:biraj-vm-main:\$HOME/dscp:1:"
  "node-c:$ANCHOR_HOST:\$HOME/.dscp:1:"
)
# All three are Tier 1 here, which is a test-bed stand-in for three lab
# machines. D16 sizes a job against Tier 1 alone, so with one anchor no job
# needing two machines is ever admitted.

agents_down() {
  for entry in "${POOL[@]}"; do
    IFS=: read -r _ host _ _ _ <<< "$entry"
    if [ "$host" = "-" ]; then
      pgrep -x dscp-worker | xargs -r kill 2>/dev/null || true
    else
      ssh -n "$host" 'pgrep -x dscp-worker | xargs -r kill 2>/dev/null || true'
    fi
  done
}

case "${1:-status}" in
up)
  db="${2:-orchestrator}"
  echo "==> orchestrator on $ANCHOR_HOST"
  ssh -n "$ANCHOR_HOST" "ss -ltnp 2>/dev/null | grep 8000 | grep -o 'pid=[0-9]*' | cut -d= -f2 | xargs -r kill 2>/dev/null || true"
  sleep 2
  # `;` and not `&&`. `cd X && cmd >log &` backgrounds the whole chain, and the
  # chain's stdout is still the ssh channel however well `cmd`'s is redirected,
  # so ssh waits for it and `pool.sh up` hangs on its first launch. Only the
  # setsid call may be backgrounded.
  ssh -n "$ANCHOR_HOST" "cd \$HOME/.dscp/repo; setsid nohup \$HOME/.dscp/runtime/py312/bin/python3 \
    scripts/ops/orchestrator.py --host 0.0.0.0 --port 8000 --db \$HOME/.dscp/data/$db.db \
    > \$HOME/.dscp/logs/orchestrator.log 2>&1 < /dev/null & echo started" > /dev/null 2>&1
  # Wait for it to bind rather than sleeping a guess. uvicorn takes a few
  # seconds to import the app and restore the store.
  for _ in $(seq 1 30); do
    curl -sf --max-time 3 "$ORCH/health" >/dev/null 2>&1 && break
    sleep 1
  done
  curl -sf --max-time 5 "$ORCH/health" || { echo "orchestrator did not come up" >&2; exit 1; }
  echo
  agents_down; sleep 1
  for entry in "${POOL[@]}"; do
    IFS=: read -r name host home tier extra <<< "$entry"
    echo "==> agent $name (tier $tier)${extra:+ [$extra]}"
    env="DSCP_ORCHESTRATOR=$ORCH DSCP_NODE_ID=$name DSCP_TIER=$tier $extra"
    if [ "$host" = "-" ]; then
      h=$(eval echo "$home")
      # An array, not a string. `env $env` relies on word splitting to separate
      # the assignments, which also splits a path containing a space - and
      # node-a's home is now on a partition mounted at "New Volume". The whole
      # launch became `env DSCP_HOME=/run/media/tonibirat/New` followed by a
      # command called `Volume/dscp`.
      local_env=(
        "DSCP_HOME=$h"
        "DSCP_ORCHESTRATOR=$ORCH" "DSCP_NODE_ID=$name" "DSCP_TIER=$tier"
        "DSCP_TRAINER=$h/repo/worker/trainer.py"
      )
      [ -n "$extra" ] && local_env+=("$extra")
      mkdir -p "$h/logs"
      env "${local_env[@]}" setsid nohup "$h/bin/dscp-worker" agent \
        > "$h/logs/agent.log" 2>&1 < /dev/null &
    else
      ssh -n "$host" "h=\$(eval echo $home); mkdir -p \$h/logs; \
        DSCP_HOME=\$h $env DSCP_TRAINER=\$h/repo/worker/trainer.py \
        setsid nohup \$h/bin/dscp-worker agent > \$h/logs/agent.log 2>&1 < /dev/null & echo started" > /dev/null 2>&1
    fi
  done
  sleep 4
  "$0" status
  ;;
down)
  agents_down
  ssh -n "$ANCHOR_HOST" "ss -ltnp 2>/dev/null | grep 8000 | grep -o 'pid=[0-9]*' | cut -d= -f2 | xargs -r kill 2>/dev/null || true"
  echo "pool down"
  ;;
status)
  if ! curl -s --max-time 8 "$ORCH/api/v1/workers" -o /tmp/dscp-pool.json; then
    echo "  orchestrator unreachable at $ORCH"; exit 1
  fi
  python3 - /tmp/dscp-pool.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  {d['count']} registered, {d['dispatchable']} dispatchable, "
      f"{d['unmeasured_links']} unmeasured link(s)")
for w in sorted(d["workers"], key=lambda x: x["node_id"]):
    print(f"    {w['node_id']:<8} tier{w['tier']}  {w['vram_free_gb']:5.2f} GB  "
          f"{w['health']:<9} {w['host']}:{w['port']}")
PY
  ;;
*) echo "usage: $0 {up [db]|down|status}" >&2; exit 2 ;;
esac
