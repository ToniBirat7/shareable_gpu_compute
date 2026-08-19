---
type: source
title: "libp2p NAT Traversal — DCUtR + Circuit Relay v2"
tags: [p2p, nat]
created: 2026-06-11
domain: p2p-networking
merged_from: research/p2p-networking
---

# libp2p NAT Traversal

## Key findings

- Hivemind DHT requires at least one bootstrap peer with a reachable public IP. Peers behind NAT can join as client_mode=True (outbound-only, no incoming connections) or full peers if their router supports hole punching. A fully NAT-only swarm is not supported by default.
- Hivemind offers use_ipfs=True as an experimental relay fallback for fully-NATted deployments, but the official docs explicitly warn it 'may be unreliable and depend heavily on the availability of public IPFS nodes.'
- Real-world hole-punch success rate (libp2p DCUtR, 4.4M attempts, 85,000+ networks, 167 countries): conditional success = 70% ± 7.1% (given relay reservation and public address discovery succeed). Unconditional end-to-end rate is lower due to ~29% failure at prerequisite stages.
- TCP and QUIC achieve statistically identical ~70% hole-punch success rates in the DCUtR large-scale study — challenging the conventional wisdom that UDP/QUIC is easier to traverse. DCUtR's RTT-based synchronization mechanism is the equalizer.
- 97.6% of successful hole punches complete on the first attempt; retries are rarely needed when the protocol succeeds at all.
- Symmetric NAT (Endpoint-Dependent Mapping) is the primary hard blocker for hole punching. Approximately 11% of peers in the 2011 Halkes et al. study used EDM/symmetric NAT; CGNAT deployments used Address-and-Port-Dependent Mapping in 40% of cases as of 2016 (Richter et al.). Both figures have likely grown with IPv4 exhaustion.
