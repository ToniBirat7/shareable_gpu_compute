#!/usr/bin/env bash
# Print the bootstrap node's full /p2p/ multiaddr and append it to .env.
#
# Hivemind cannot join a DHT from a multiaddr that lacks /p2p/<PeerID>.
# The bootstrap node only has a stable PeerID when DSCP_DHT_IDENTITY_PATH is
# set (docker-compose does this), so run this once after the bootstrap is up.
#
#   docker compose up -d daemon-bootstrap
#   ./scripts/bootstrap-maddr.sh
#   docker compose up daemon-peer
set -euo pipefail

API="${1:-http://localhost:8000}"

maddr=$(curl -sf "${API}/dht/info" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["bootstrap_multiaddr"])')

if [ -z "$maddr" ]; then
  echo "error: bootstrap node has no PeerID yet (is the DHT started?)" >&2
  exit 1
fi

echo "bootstrap multiaddr: $maddr"

if grep -q '^DSCP_BOOTSTRAP_PEERS=' .env 2>/dev/null; then
  sed -i "s|^DSCP_BOOTSTRAP_PEERS=.*|DSCP_BOOTSTRAP_PEERS=${maddr}|" .env
  echo "updated DSCP_BOOTSTRAP_PEERS in .env"
else
  echo "DSCP_BOOTSTRAP_PEERS=${maddr}" >> .env
  echo "appended DSCP_BOOTSTRAP_PEERS to .env"
fi
