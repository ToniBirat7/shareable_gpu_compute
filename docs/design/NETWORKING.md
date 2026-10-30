# Transport and Connectivity

Research on QUIC, HTTP/3, and the connectivity layer for a campus GPU pool.
Note: Superseded in parts by decisions D24 (device keys), D28 (wired links), D30 (kind-4 raw data framing and QUIC rejection), D36 (zero setup), and D37 (pinned TLS). `DECISIONS.md` is the locked authority.

---

## 1. Two different transport problems

Conflating these is the main mistake available here.

| | Control plane | Data plane |
|---|---|---|
| Carries | discovery, heartbeats, layer assignment, job state, credit reporting | activation tensors, gradients, weight shards |
| Message size | bytes to kilobytes | **8 KB (decode) to 33 MB (training)** |
| Rate | a few per second | per micro-batch, sustained |
| Cares about | latency, resilience, surviving network changes | raw throughput, CPU cost per byte |
| Right protocol | **QUIC** | **measure; probably TCP** |

The rest of this document explains why those two answers differ.

---

## 2. What QUIC genuinely gives us

### Connection migration, which is the feature that matters most here

TCP identifies a connection by the 4-tuple of source IP, source port, destination IP, destination port. Change any one and the connection dies. QUIC identifies connections by **Connection IDs**, decoupled from IP and port, so a connection survives an address change transparently to the application. All streams and datagram flows migrate to the new path.

For a pool of **laptops**, this is not a nicety. A student walks from the library to a lecture hall, roams to a different access point, gets a new IP, and with TCP every peer connection drops and the pipeline stalls. With QUIC the session continues. This single property is worth more to us than it is to most users of QUIC, because our nodes are the most mobile nodes anyone has tried to build a compute pool from.

### No head-of-line blocking across streams

One lost packet in TCP stalls everything behind it, including logically unrelated data. QUIC streams are independent, so a stalled tensor transfer does not block heartbeats, and a lost heartbeat does not block a tensor. On a lossy shared wireless medium, this separation is real.

### Other properties worth having

- **0-RTT reconnection** for peers that have talked before, which is most of them.
- **Encryption is mandatory**, not optional. TLS 1.3 is built into the handshake, so there is no unencrypted deployment mode to accidentally ship.
- **Userspace implementation** means we can change congestion control without kernel changes or admin rights.

---

## 3. What QUIC costs, and where it loses

This is the part that is usually omitted, and it changes the design.

**CPU: roughly 2-4x per byte versus TCP+TLS.** QUIC does reliability, ordering, and congestion control in userspace rather than the kernel. On a laptop already saturating its GPU and thermally throttling, spending 2-4x the CPU on the network is not free.

**macOS has no UDP Generic Segmentation Offload.** On Linux, a QUIC stack hands the kernel a 64 KB buffer and the kernel splits it into packets, so one syscall sends dozens. On macOS it is one `sendmsg` per ~1400-byte packet. Measured consequence: **QUIC on macOS is syscall-bound at roughly 137 MB/s**, and a single QUIC stream can lose to TCP on bulk transfer **by up to 16x under Wi-Fi loss**.

Half our target hardware is Apple Silicon. A protocol choice that is 16x slower on half the fleet for the largest transfers is a choice that has to be made deliberately.

**GSO is not optional where it exists.** Coalescing 10 UDP packets per send raised QUIC throughput from 240 to 348 Mbps, and 20 packets took it to 431 Mbps. Any QUIC implementation we use must enable GSO on Linux and we must expect to tune UDP socket buffers, which are a common silent throughput ceiling.

**QUIC on clean links is not faster than TCP.** It converges with HTTP/2 on low-latency links. QUIC improves *resilience*, not peak throughput. Choosing it for speed is choosing it for the wrong reason.

**Campus networks may throttle or block UDP.** QUIC rides UDP/443. Some enterprise middleboxes deprioritise or drop sustained UDP that is not recognised. A TCP fallback path is mandatory, not a nice-to-have.

---

## 4. The decision

**Control plane: QUIC.** Small messages, latency-sensitive, and connection migration is exactly the property we need for mobile nodes. The CPU cost is irrelevant at kilobyte scale.

**Data plane: start with TCP, measure, then decide.** The bulk activation path is throughput-bound and CPU-sensitive, and the macOS GSO gap points the wrong way. Do not adopt QUIC here on aesthetics.

Benchmark to run before committing, on real target hardware:

```
transfer 33 MB, Linux <-> Linux, TCP vs QUIC, wired and Wi-Fi
transfer 33 MB, Linux <-> macOS, TCP vs QUIC, wired and Wi-Fi
transfer 8 KB  x 1000, both protocols          # decode-path latency
measure CPU% during each                        # the number that decides it
```

Design the transport as a **trait/interface with TCP and QUIC implementations** so this is a configuration decision rather than a rewrite. This is cheap to do at the start and expensive to retrofit.

**HTTP/3 specifically: no.** HTTP/3 is HTTP semantics over QUIC. We do not need HTTP semantics on the data path; we need to move a tensor. HTTP framing, headers, and method semantics are pure overhead for that. Use raw QUIC streams. Keep HTTP/1.1 or HTTP/2 for the local web UI and the orchestrator API, where the ecosystem and debuggability are worth more than the protocol version.

**gRPC: probably not.** It brings protobuf codegen and a heavy dependency for a message shape that is one header plus one opaque byte blob. Reported behaviour of gRPC-over-QUIC is "faster seeks, slower bulk", which is the wrong trade for us.

**Serialization: keep safetensors, drop base64.** Base64 inflates every transfer by exactly 33.3% for no benefit once the transport is binary-clean. The existing `runner.py` base64-encodes tensors because it was written against a JSON REST API. Sending raw bytes removes a third of the traffic and two CPU passes per hop.

---

## 5. Connectivity: getting a socket at all

Transport is moot if peers cannot reach each other. On a campus network, that is the default case.

### The blocker

Most university and enterprise WiFi enables **client isolation**, blocking layer-2 forwarding between clients on the same SSID. Peers can reach the gateway and the internet but cannot see each other. No ARP, no broadcast, no direct sockets. It is deliberate security policy and it will not be waived for a student project.

This is why exo's UDP-broadcast discovery cannot work here, and why any mDNS-based design is dead on arrival.

**Test this first, on the actual network, before building anything:**

```bash
# laptop A
python3 -m http.server 8000
# laptop B, same SSID
curl -m 5 http://<A-address>:8000    # timeout => client isolation is on
```

### The solution

Adopt [Tailscale's DERP architecture](https://tailscale.com/blog/nat-traversal-improvements-pt-1). The property that matters:

> Every connection begins via DERP, then upgrades to a direct link if possible.

Because connections *start* relayed and only opportunistically become direct, **connectivity never depends on hole-punching succeeding**. Reported direct-connection success is >90%; the remaining 10% still work, relayed. Relays forward ciphertext and never decrypt, so end-to-end encryption holds regardless of path.

Under AP isolation we land in the relayed tier: laptop → relay → laptop. We pay one extra hop of latency and the relay's bandwidth. We do not fail.

The latency budget tolerates this. Per `../research/FEASIBILITY_REALITY_CHECK.md`, compute exceeds communication by roughly 6x at training sequence lengths. A relay hop consumes part of that margin rather than erasing it.

### Three ways to get it

| Option | Cost | When |
|---|---|---|
| **Require Tailscale as a prerequisite** | Zero code | Phase 0. Get a working pilot without writing any networking. |
| **Embed a WireGuard mesh in the binary** | Real work | Once the pilot works and the two-install story becomes the main complaint. |
| **Self-host `headscale` + own relay on a VPS** | A VPS, ~$5/mo | The institutional pitch. University keeps control, no third-party dependency, no per-seat cost. |

Skip hand-rolled STUN, TURN, and NAT traversal entirely. It is a solved problem and re-solving it is a year we do not have.

---

## 6. Summary

| Decision | Choice | Reason |
|---|---|---|
| Control plane | QUIC | Connection migration for mobile laptops; stream independence |
| Data plane | TCP first, QUIC behind an interface | macOS lacks UDP GSO; QUIC costs 2-4x CPU/byte and can lose 16x on bulk under Wi-Fi loss |
| HTTP/3 | No | HTTP semantics are overhead on a tensor path. Raw QUIC streams instead. |
| gRPC | No | Heavy dependency; "faster seeks, slower bulk" is the wrong trade |
| Serialization | safetensors, raw binary | Drops the 33% base64 tax and two CPU passes per hop |
| Discovery | Not mDNS, not UDP broadcast | Both are exactly what AP isolation blocks |
| Connectivity | WireGuard mesh with relay fallback | Only design where connectivity does not depend on hole-punching |
| NAT traversal | Do not build | Solved; adopt it |

The honest summary: **the interesting protocol question is not TCP versus QUIC. It is whether two laptops on the same campus WiFi can open a socket at all.** Answer that first, empirically, this week. Everything else is tuning.

---

## Sources

- [Connection Migration - quic-go docs](https://quic-go.net/docs/quic/connection-migration/) / [How QUIC Helps You Seamlessly Connect to Different Networks](https://pulse.internetsociety.org/blog/how-quic-helps-you-seamlessly-connect-to-different-networks)
- [Measuring QUIC vs TCP computational efficiency (Fastly)](https://www.fastly.com/blog/measuring-quic-vs-tcp-computational-efficiency)
- [UDP Buffer Sizes - quic-go wiki](https://github.com/quic-go/quic-go/wiki/UDP-Buffer-Sizes) / [Optimizations - quic-go docs](https://quic-go.net/docs/quic/optimizations/)
- [gRPC over QUIC: faster seeks, slower bulk](https://dev.to/mfc_keibisoft/grpc-over-quic-faster-seeks-slower-bulk-3ia6)
- [How Tailscale is improving NAT traversal](https://tailscale.com/blog/nat-traversal-improvements-pt-1) / [Peer Relays and DERP](https://www.sitepoint.com/tailscale-peer-relays-nat-traversal-derp/)
- [What Is AP Isolation?](https://www.tp-link.com/us/blog/2586/what-is-ap-isolation-and-when-to-enable-it-/) / [Client Isolation in UniFi](https://help.ui.com/hc/en-us/articles/18965560820247-Implementing-Network-and-Client-Isolation-in-UniFi)
- [HTTP/2 vs HTTP/3 and QUIC: Practical Guide 2026](https://khimananda.com/blog/http-2-vs-http-3-and-quic)
