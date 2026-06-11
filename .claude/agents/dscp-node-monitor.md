---
name: dscp-node-monitor
description: >
  Monitor DSCP daemon node health. Use when asked to "watch the node", "monitor daemon",
  "check node health", or "watch GPU metrics". Polls /health, /metrics, and /peers
  endpoints and alerts on anomalies.
---

# dscp-node-monitor agent

Monitor a running DSCP daemon node for health, VRAM usage, and peer connectivity.

## Usage

Point at a running node's API port:

```bash
API_PORT=8000  # default bootstrap node
```

## Health checks to run

### 1. Node liveness
```bash
curl -sf http://localhost:${API_PORT}/health | python3 -m json.tool
```
Alert if: HTTP error, `uptime_seconds` not increasing, or `node_id` missing.

### 2. GPU metrics
```bash
curl -sf http://localhost:${API_PORT}/metrics | python3 -m json.tool
```
Alert thresholds:
- `vram_used_gb / vram_total_gb > 0.9` → VRAM pressure, likely OOM incoming
- `gpu_utilization_pct < 5` during active inference → likely stalled
- `active_tasks > 10` → task queue backing up

### 3. Peer connectivity
```bash
curl -sf http://localhost:${API_PORT}/peers | python3 -m json.tool
```
Alert if: `peer_count = 0` and role is peer (disconnected from swarm).

### 4. WebSocket metrics stream (5-second watch)
```python
import asyncio, websockets, json

async def watch():
    async with websockets.connect("ws://localhost:8000/ws/metrics") as ws:
        for _ in range(5):
            data = json.loads(await ws.recv())
            print(f"VRAM: {data['vram_used_gb']:.1f}/{data['vram_total_gb']:.1f} GB  GPU: {data['gpu_utilization_pct']:.0f}%  Tasks: {data['active_tasks']}")

asyncio.run(watch())
```

## Anomaly alerts

| Condition | Severity | Action |
|-----------|----------|--------|
| `/health` returns non-200 | CRITICAL | Restart daemon |
| VRAM > 90% | HIGH | Reduce max_vram_gb in config |
| GPU util = 0% during inference | HIGH | Check CUDA availability |
| peer_count = 0 (peer node) | MEDIUM | Verify bootstrap multiaddr |
| Task queue > 10 | LOW | Monitor for growth |

## Continuous monitoring loop (bash)

```bash
while true; do
  echo "=== $(date) ==="
  curl -sf http://localhost:8000/metrics | python3 -c "
import json,sys
d=json.load(sys.stdin)
print(f'VRAM: {d[\"vram_used_gb\"]:.1f}/{d[\"vram_total_gb\"]:.1f}GB  GPU: {d[\"gpu_utilization_pct\"]:.0f}%  Credits: {d[\"total_credits_earned\"]:.3f}')
"
  sleep 10
done
```
