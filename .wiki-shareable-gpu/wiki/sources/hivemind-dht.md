---
type: source
title: "Hivemind DHT"
tags: [p2p, dht]
created: 2026-06-11
domain: p2p-networking
merged_from: research/p2p-networking
---

# Hivemind DHT

## Key findings

- Hivemind DHT is Kademlia-inspired (bucket_size=20 as K, parallel_rpc as alpha) running over libp2p transport — not raw gRPC, not raw QUIC. Transport abstraction is in hivemind/p2p/.
- NAT traversal without port forwarding: Petals (production Hivemind) explicitly documents 'usually you don't need to configure anything to start.' Nodes behind NAT automatically fall back to libp2p Circuit Relay v2, which routes traffic through a relay peer.
- DHT handshake / operation latency at 1024 peers (simulated on one machine): mean store = 14.87 ms, mean get = 6.64 ms, 100% success rate. The per-RPC wait_timeout is 3 seconds before a request is considered lost. Real-world internet latency adds on top of these figures.
- Swarm size: 1024 peers is the largest formally benchmarked size (single-machine simulation). The library README claims design target of 'thousands of volunteers.' No hard cap is documented. Kademlia O(log n) lookup complexity means doubling the swarm adds only one extra hop.
- QUIC/UDP hole punching (DCUtR) in libp2p: ~70% ± 7.1% success rate across 4.4 million attempts from 85,000+ distinct networks (Dec 2022–Jan 2023 campaign). TCP and QUIC achieve statistically comparable ~70% success rates — QUIC is NOT meaningfully superior for consumer NAT traversal.
- Symmetric NAT is the main blocker for hole punching — approximately 15–30% of consumer routers use endpoint-dependent (symmetric) NAT, which breaks DCUtR. For these nodes, libp2p Circuit Relay v2 is the automatic fallback.
