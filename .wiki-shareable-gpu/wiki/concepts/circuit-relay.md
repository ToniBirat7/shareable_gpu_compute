---
type: concept
title: "Circuit Relay v2"
tags: [p2p, nat]
domain: p2p-networking
merged_from: research/p2p-networking
---

# Circuit Relay v2

Relay fallback when DCUtR hole-punch fails (~30%). Fix:

```python
# daemon/node/registry.py
dht = hivemind.DHT(
    initial_peers=bootstrap_peers,
    use_auto_relay=True,
    client_mode=(role == "peer"),
    start=True,
)
```
