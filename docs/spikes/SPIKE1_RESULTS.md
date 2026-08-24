# Spike 1 Results - 2026-08-21, "Nepa works" Wi-Fi

Two Linux laptops, same SSID, measured in both directions.
Raw tool: `scripts/spike1_netcheck.py`.

| | Machine A | Machine B |
|---|---|---|
| Address | 192.168.10.123 | 192.168.10.22 |
| Wi-Fi channel | **5220 MHz** (ch 44) | **5785 MHz** (ch 157) |
| Signal | **-62 dBm** | **-52 dBm** |
| PHY tx / rx | 351 / **162** Mbit/s | 650 / 585 Mbit/s |

---

## 1. Connectivity: better than assumed

| Test | Result |
|---|---|
| Direct TCP peer-to-peer | **YES**, both directions |
| UDP (QUIC precondition) | **YES**, 20/20 replies both directions |
| UDP broadcast | **Received** - `[broadcast] datagram from 192.168.10.22` |
| ICMP / ARP | Works; ARP resolves to the peer's MAC on `wlan0` |
| AP / client isolation | **None on this network** |

**D8's relay is a fallback here, not a requirement.** The design still keeps it, because a
university network may isolate where a small office network does not, and D8 costs nothing when
direct connections succeed.

A false negative was ruled out along the way: the first runs failed in *both* directions, which
looks exactly like AP isolation. It was `ufw` active on both machines. ICMP and ARP succeeding is
what distinguishes the two, since client isolation blocks layer-2 forwarding and would break ARP.
**Always check ARP before concluding isolation.**

## 2. Latency

| | A → B | B → A |
|---|---|---|
| p50 | 3.32 ms | 3.5 ms |
| p95 | 14.24 ms | - |
| p99 | 31.62 ms | 18.6 ms |
| max | 74.72 ms | 22.5 ms |
| **jitter ratio (max/p50)** | **22.5x** | **6.5x** |

Jitter is both high and asymmetric. This is direct support for D13: a fixed short timeout would
evict healthy nodes repeatedly, and each false eviction costs a real group drain.

## 3. Throughput, and the finding that matters

| Payload | A → B up | A → B down | B → A up | B → A down |
|---|---|---|---|---|
| 8 KB (decode) | 1.50 MB/s | 1.49 MB/s | 2.20 MB/s | 1.53 MB/s |
| 1 MB | 9.35 | 10.02 | 7.46 | 8.78 |
| 16.8 MB (train fwd) | 20.84 | 11.13 | 9.00 | 21.22 |
| **33.6 MB (fwd+bwd)** | **18.84** | 11.39 | **8.40** | 26.03 |
| Sustained 20s | **26.64 mean** (14.7-35.8) | | **9.84 mean** (4.3-13.1) | |

### The compute-to-communication margin collapsed

`FEASIBILITY_REALITY_CHECK.md` §2 assumed ~400 Mbps effective, giving 0.67 s per 33.6 MB boundary
against 4.10 s of compute on a 3060 laptop - a **6.1x** margin, and the basis for concluding
"bandwidth is not your bottleneck."

Measured:

| | Assumed | Measured |
|---|---|---|
| Effective bandwidth | ~400 Mbps | **67-213 Mbps** |
| 33.6 MB transfer | 0.67 s | **1.78 s best, 3.99 s worst** |
| compute ÷ comm | **6.1x** | **2.3x best, 1.0x worst** |

**In the worst direction, moving one activation takes 3.99 s and computing on it takes 4.10 s.**

The square-cube law still holds directionally: compute does still meet or exceed communication. But
the constant was wrong by roughly 6x, and the comfortable margin is gone.

## 4. Why the link is asymmetric, and why it is not a fluke

Machine B has the objectively better radio: -52 dBm versus -62 dBm, and 650 Mbit/s PHY versus 351.
Yet B uploads at 9.84 MB/s while A uploads at 26.64 MB/s.

The cause is **A's receive path**: 162 Mbit/s rx on a 40 MHz channel. B's uploads are capped by
what A can receive, not by what B can send. Achieved throughput lands at roughly 50-60% of the
limiting PHY rate in both directions, which is normal for Wi-Fi.

The two machines are also **on different 5 GHz channels - 5220 and 5785 MHz - so they are
associated with different radios or different access points.** Traffic crosses two wireless hops
plus whatever backhaul links them.

This makes the result *more* representative of the real target, not less. A university department
spans many access points; peers will routinely be on different radios in different rooms.

### Three consequences for the design

1. **PHY rate is not throughput.** Budget ~50-60% of the negotiated rate.
2. **Device specs do not predict link quality.** A 10 dB signal difference between two laptops in
   the same building is a 10x power difference, and the better-specified machine was the slower
   uploader here. The topology solver must **measure actual pairwise, per-direction throughput** and
   cannot infer it from hardware.
3. **Per-link, not per-node.** D6 currently weights assignment by VRAM. It also needs directional
   link capacity, since a pipeline runs at the speed of its slowest hop.

## 5. What was ruled out

**The Oracle/WireGuard hypothesis is false.** SSH to machine B reaches it via a public host and a
WireGuard tunnel, so it was reasonable to suspect the measurements were routed the same way. They
were not. Both kernels report a direct route:

```
A: 192.168.10.22  dev wlan0 src 192.168.10.123
B: 192.168.10.123 dev wlan0 src 192.168.10.22
```

`wg0` was not in either path, ARP resolved to a directly reachable MAC on `wlan0`, and 3.3 ms p50
latency is local-Wi-Fi scale rather than a round trip to a cloud region. SSH was the control
channel only; the measured traffic was laptop → AP → laptop.

**These numbers stand.**

## 6. Actions

| # | Action | Status |
|---|---|---|
| 1 | Replace the 0.67 s estimate in `FEASIBILITY_REALITY_CHECK.md` §2 with measured values | done |
| 2 | Revise D6: smaller groups (4-6 stages), more data-parallel groups | done, see D6 |
| 3 | Extend D6's solver input to per-link directional throughput | done, see D6 |
| 4 | Keep D8 relay-first, downgraded from "required here" to "required in general" | no change |
| 5 | D13 phi-accrual confirmed necessary by 22.5x jitter | no change |
| 6 | Re-measure on the real campus network before committing group sizes | pending |

## 7. Reproducing

```bash
# scope the firewall to the peer only, on BOTH machines
sudo ufw allow from <peer-ip> to any port 47600 proto tcp
sudo ufw allow from <peer-ip> to any port 47601:47602 proto udp

# machine A
python3 scripts/spike1_netcheck.py server
# machine B
python3 scripts/spike1_netcheck.py client <A-ip>
# then swap and repeat

# remove when done
sudo ufw delete allow from <peer-ip> to any port 47600 proto tcp
sudo ufw delete allow from <peer-ip> to any port 47601:47602 proto udp
```
