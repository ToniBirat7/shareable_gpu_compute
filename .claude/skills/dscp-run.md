---
name: dscp-run
description: >
  Start DSCP daemon nodes (bootstrap or peer). Use when asked to "start the daemon",
  "run the node", "start bootstrap", or "start a peer node". Handles uv invocation,
  env var setup, and provides the multiaddr for peer connections.
---

# dscp-run skill

Start one or more DSCP daemon nodes for local testing or production.

## Prerequisites

```bash
uv sync --extra dev        # install all deps
cp .env.example .env       # configure DSCP_* vars
```

## Bootstrap node (first node — creates DHT)

```bash
uv run daemon/main.py --role=bootstrap
# API: http://localhost:8000
# DHT: port 31337
# After startup, copy the multiaddr from logs: /ip4/...
```

## Peer node (joins existing DHT)

```bash
uv run daemon/main.py --role=peer --bootstrap=<multiaddr_from_bootstrap>
# API: http://localhost:8001  (set DSCP_API_PORT=8001 in .env)
# DHT: port 31338             (set DSCP_PORT=31338 in .env)
```

## Two-node local test (two terminals)

Terminal 1:
```bash
DSCP_PORT=31337 DSCP_API_PORT=8000 uv run daemon/main.py --role=bootstrap
```

Terminal 2 (copy multiaddr from terminal 1 output):
```bash
DSCP_PORT=31338 DSCP_API_PORT=8001 uv run daemon/main.py --role=peer --bootstrap=<multiaddr>
```

## Health check

```bash
curl http://localhost:8000/health
curl http://localhost:8000/peers
curl http://localhost:8000/metrics
```

## Key env vars

| Var | Default | Purpose |
|-----|---------|---------|
| `DSCP_NODE_ID` | auto UUID | Stable peer identity |
| `DSCP_PORT` | 31337 | Hivemind DHT port |
| `DSCP_API_PORT` | 8000 | FastAPI port |
| `DSCP_MAX_VRAM_GB` | 5.5 | VRAM cap for layer allocation |
| `DSCP_QUANTIZATION` | 4bit | NF4 quantization |
| `DSCP_MODEL_CACHE_DIR` | ~/.cache/dscp/models | HuggingFace model cache |
