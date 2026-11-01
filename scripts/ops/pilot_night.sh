#!/usr/bin/env bash
# The pilot's nights (docs/design/PILOT.md, step 6). Both machines stay on day and
# night (the owner's word 2026-11-01), so the pool is emptied each evening and
# filled each morning by stopping and starting the pilot workers, and each act is
# a line in node-c's intervention log. Run it from node-a, by hand: nothing of the
# project is scheduled on node-a.
#
#   scripts/ops/pilot_night.sh evening   # node-a leaves, then node-c: the pool empties
#   scripts/ops/pilot_night.sh morning   # node-c anchors, node-a joins at a later outer sync
#
# The order is the week's arrivals and departures: node-a leaving first excuses its
# group, and joining after node-c has planned the morning admits it at a boundary.
set -euo pipefail

NODE_C=(-o ConnectTimeout=15 -o BatchMode=yes -o HostName=100.110.244.74 -o Port=22 nworks-second)
WHO="${PILOT_WHO:-$USER}"
JOIN_AFTER_S="${PILOT_JOIN_AFTER_S:-1800}"

log() {
    local line
    line="$(date -u +%Y-%m-%dT%H:%M:%SZ) $WHO: $1"
    ssh "${NODE_C[@]}" "echo $(printf '%q' "$line") >> ~/.dscp-office-pool/interventions.log"
    echo "$line"
}

case "${1:-}" in
evening)
    systemctl --user stop dscp-pilot-worker.service
    log "night: stopped node-a's pilot worker, the laptop's evening departure"
    ssh "${NODE_C[@]}" 'systemctl --user stop dscp-pilot-worker.service'
    log "night: stopped node-c's pilot worker, the pool is empty until morning"
    ;;
morning)
    ssh "${NODE_C[@]}" 'systemctl --user start dscp-pilot-worker.service'
    log "morning: started node-c's pilot worker, the anchor"
    echo "node-a joins in ${JOIN_AFTER_S} s, after node-c has planned the morning"
    sleep "$JOIN_AFTER_S"
    systemctl --user start dscp-pilot-worker.service
    log "morning: started node-a's pilot worker, the laptop's arrival"
    ;;
*)
    echo "usage: $0 evening|morning" >&2
    exit 2
    ;;
esac
