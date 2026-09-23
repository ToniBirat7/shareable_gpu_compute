#!/usr/bin/env bash
# demo.sh — start a 2-node DSCP pipeline and run a test inference
#
# Usage:
#   ./scripts/demo.sh                    # default prompt
#   ./scripts/demo.sh "Tell me a joke"   # custom prompt
#
# Prerequisites:
#   - docker compose build (images built)
#   - NVIDIA Container Toolkit (nvidia-smi works)
#   - 2× GPU available (or use DSCP_LOAD_MODEL=0 for a dry run)

set -euo pipefail

PROMPT="${1:-Hello, my name is}"
BOOTSTRAP_URL="http://localhost:8000"
PEER_URL="http://localhost:8001"

cleanup() {
    echo ""
    echo "==> Stopping nodes..."
    docker compose down --remove-orphans 2>/dev/null || true
}
trap cleanup EXIT

echo "==> Building images..."
docker compose build --quiet

echo "==> Starting bootstrap node..."
docker compose up -d daemon-bootstrap

echo "==> Waiting for bootstrap to be ready..."
# Use the daemon's own wait-ready logic via dscp CLI (or plain curl poll)
until docker compose exec -T daemon-bootstrap curl -sf http://localhost:8000/ready >/dev/null 2>&1; do
    echo "    ... not ready yet"
    sleep 3
done
echo "    bootstrap ready"

echo "==> Starting peer node..."
docker compose up -d daemon-peer

echo "==> Waiting for peer to be ready..."
until docker compose exec -T daemon-peer curl -sf http://localhost:8000/ready >/dev/null 2>&1; do
    echo "    ... not ready yet"
    sleep 3
done
echo "    peer ready"

echo ""
echo "==> Network status:"
curl -sf "$BOOTSTRAP_URL/peers" | python3 -m json.tool

echo ""
echo "==> Running inference: \"$PROMPT\""
curl -sf "$BOOTSTRAP_URL/inference" \
    -H "Content-Type: application/json" \
    -d "{\"prompt\": \"$PROMPT\", \"model_name\": \"TinyLlama/TinyLlama-1.1B-Chat-v1.0\", \"max_tokens\": 64}" \
    | python3 -m json.tool

echo ""
echo "==> Metrics (bootstrap):"
curl -sf "$BOOTSTRAP_URL/metrics" | python3 -m json.tool

echo ""
echo "==> Credits (bootstrap):"
curl -sf "$BOOTSTRAP_URL/credits" | python3 -m json.tool

echo ""
echo "Demo complete. Dashboard running at http://localhost:3000 if started with:"
echo "  docker compose up dashboard"
