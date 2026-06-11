---
type: synthesis
title: "P2P Networking Findings"
domain: p2p-networking
created: 2026-06-11
---

# P2P Networking Domain Findings

## Key finding

Two consumer nodes both behind NAT cannot reliably reach each other with the current DSCP Hivemind DHT configuration. The existing `create_dht_node()` passes no relay or client-mode flags, so NATted peers that cannot hole-punch (roughly 30% of real-world NATs) will silently fail to connect. The fix is one parameter: `use_auto_relay=True` in the `hivemind.DHT(...)` constructor, plus at least one publicly-reachable bootstrap node with a stable IP.

## NAT verdict

PARTIAL — Hivemind DHT supports NAT traversal, but not unconditionally. The libp2p DCUtR hole-punching protocol (used under the hood) succeeds for ~70% of consumer NAT pairs in large-scale empirical studies (6.25M+ attempts). The remaining ~30% of strict or symmetric NATs require Circuit Relay v2 fallback via `use_auto_relay=True`. A fully-NATted swarm with zero public-IP nodes is not supported; at least one bootstrap node with a reachable public IP is a hard requirement. The current DSCP codebase does not pass `use_auto_relay=True`, leaving the 30% failure case silently unhandled.

## Feasibility verdict

FEASIBLE with a small targeted fix. Adding `use_auto_relay=True` to `create_dht_node()` covers the relay fallback path for ~100% of consumer NAT topologies, at the cost of slightly higher latency for relayed connections. A single bootstrap VPS (cheap, ~$5/mo) satisfies the public-IP requirement. The overall DSCP P2P networking layer is sound; the gap is a one-line parameter omission, not an architectural flaw.

## Synthesis

# P2P Networking — DSCP / Hivemind DHT

## Transport Stack

Hivemind DHT is Kademlia-inspired (bucket size K=20, parallel RPCs alpha configurable) running over libp2p, not raw gRPC or raw QUIC. The transport layer lives in `hivemind/p2p/` and supports both TCP and QUIC simultaneously. DSCP already binds both in `create_dht_node()`:

```
/ip4/0.0.0.0/tcp/31337
/ip4/0.0.0.0/udp/31337/quic
```

This is correct. TCP and QUIC achieve statistically equivalent hole-punching success rates per independent large-scale measurement (arXiv:2604.12484).

## NAT Traversal: What Actually Happens

libp2p uses the DCUtR (Direct Connection Upgrade through Relay) protocol for hole punching. Two large-scale empirical studies measuring 6.25M and 4.4M connection attempts across 85,000+ networks in 167 countries report a **70% ± 7.1% success rate** for consumer NATs. 97.6% of successful hole-punches complete on the first attempt — the failure tail is structural, not retryable.

The remaining ~30% are strict or symmetric NATs where hole punching cannot work. These require a relay intermediary.

## NAT Traversal Options — Comparison

| Technique | Hivemind Flag | Coverage | Reliability | Notes |
|---|---|---|---|---|
| Hole punching (DCUtR) | default (auto) | ~70% of NAT pairs | High | Built-in; no config needed |
| Circuit Relay v2 | `use_auto_relay=True` | ~100% (fallback for the 30%) | Medium | Adds latency; relay node needed |
| IPFS relay | `use_ipfs=True` | ~100% (in theory) | Low | Experimental; officially discouraged in Hivemind docs |
| Client mode | `client_mode=True` | node reaches others, unreachable itself | N/A | For harvest-only nodes; no incoming inference jobs |
| Port forward / public IP | manual / bootstrap role | 100% | Highest | Required for at least one bootstrap node |

## Current DSCP Gap

`daemon/node/registry.py` `create_dht_node()` constructs `hivemind.DHT(...)` with no relay or client-mode flags. This means:

- Hole-punch succeeds: ~70% of consumer-to-consumer pairs connect fine.
- Hole-punch fails: the remaining ~30% get no fallback; connection silently drops.
- No bootstrap node with a public IP configured: the entire swarm cannot bootstrap at all.

## Required Fix

Two changes, both minimal in scope:

1. **Add `use_auto_relay=True`** to the `hivemind.DHT(...)` constructor in `create_dht_node()`. This enables Circuit Relay v2 as an automatic fallback, covering the ~30% of NATs that cannot hole-punch.

2. **Operate at least one bootstrap node on a public IP**. The Hivemind DHT docs state explicitly: "DHT functionality is severely limited by its inability to traverse NAT" — a fully-NATted swarm cannot self-bootstrap. One $5/mo VPS with a stable IP satisfies this requirement.

## What Petals (Production Hivemind) Does

The Petals project (Hivemind's reference large-scale deployment) documents: "usually you don't need to configure anything to start." This works because Petals runs dedicated bootstrap servers with public IPs and `use_auto_relay=True` enabled by default in its client wrapper. DSCP needs the same operational pattern, not just the library.

## Impact on DSCP Feasibility

The fix is a one-line parameter addition and an operational decision to run one public bootstrap node. The overall architecture — Kademlia DHT for peer discovery, Hivemind for capability advertisement, per-node heartbeat re-advertisement at 30s TTL — is sound for a consumer GPU sharing network. No structural redesign is needed.

## Actionable fix

File: `daemon/node/registry.py` — add `use_auto_relay=True, client_mode=(role=="peer")` to `create_dht_node()`.
Requires: ≥1 public bootstrap VPS.

## Checklist

- [x] DCUtR 70% hole-punch confirmed
- [x] Circuit Relay v2 fallback confirmed
- [x] One-line fix in registry.py identified
- [x] Bootstrap VPS requirement documented
