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

# name:ssh-host:home:tier
POOL=(
  "node-a:-:/run/media/tonibirat/TOSHIBA_EXT/dscp:1"
  "node-b:biraj-vm-main:\$HOME/dscp:1"
  "node-c:$ANCHOR_HOST:\$HOME/.dscp:1"
)
# All three are Tier 1 here, which is a test-bed stand-in for three lab
# machines. D16 sizes a job against Tier 1 alone, so with one anchor no job
# needing two machines is ever admitted.

agents_down() {
  for entry in "${POOL[@]}"; do
    IFS=: read -r _ host _ _ <<< "$entry"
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
    IFS=: read -r name host home tier <<< "$entry"
    echo "==> agent $name (tier $tier)"
    env="DSCP_ORCHESTRATOR=$ORCH DSCP_NODE_ID=$name DSCP_TIER=$tier"
    if [ "$host" = "-" ]; then
      h=$(eval echo "$home")
      env="DSCP_HOME=$h $env DSCP_TRAINER=$h/repo/worker/trainer.py"
      # shellcheck disable=SC2086
      env $env setsid nohup "$h/bin/dscp-worker" agent > "$h/logs/agent.log" 2>&1 < /dev/null &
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
