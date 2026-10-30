# Wire + Wi-Fi

How DSCP uses a cable and Wi-Fi together: the cable carries what is heavy, Wi-Fi carries everything else, and nobody configures an address.
The decision is D28 in [`../DECISIONS.md`](../DECISIONS.md); the arithmetic that motivated it is [`../research/WIRED_LINKS.md`](../research/WIRED_LINKS.md).
Built and checked end to end on 2026-09-23 (see *What was verified*); not yet run on two physical laptops (O11).

## What goes where

| Traffic | Size | Path |
|---|---|---|
| Registration, heartbeats, assignment polls, progress, guard verdicts | bytes to kilobytes, every few seconds | the route to the orchestrator, usually Wi-Fi |
| Pipeline activations and gradients (training) | megabytes per micro-batch | the cable, when the two stages share one |
| One position's activation per token, one token id back (inference) | kilobytes per token, latency-bound | the cable, when the two stages share one |
| Outer-sync shards, up and down (G > 1) | a whole model per group per outer step | the cable to the orchestrator, when there is one |
| Checkpoint uploads | a stage's weights or adapter | the cable to the orchestrator, when there is one |
| Link probes | 1 MB, then up to 64 MB on a fast path | whichever path is being measured |

Every heavy path falls back to the ordinary one on its own: an unplugged cable costs one retry, not a failed job.

## Zero configuration: how two machines find each other on a cable

A bare cable between two laptops has no DHCP server.
What every desktop OS does anyway is give the interface an **IPv6 link-local address** (`fe80::...`), and that is the path DSCP uses.
An address like that means nothing without its **zone**: the index of the interface the cable is plugged into, on the machine doing the dialling.
So the pieces are split by who can know them:

1. **The worker advertises** every usable interface at registration: address, kind (`wired`, `wireless`, `tunnel`, `other`), interface name, link speed. No zones. `worker/src/netif.rs`, using the `netdev` crate on Linux, macOS and Windows.
2. **The orchestrator orders** the listening stage's addresses for the dialling stage: a path a probe measured, then the cable (link-local first), then the address that has always worked, then the rest. `daemon/net/endpoints.py`.
3. **The dialling supervisor expands** each link-local address into one candidate per local wired interface, adding its own zone, and passes the list to the trainer. `netif::dial_list`.
4. **The trainer dials in order** with a mutual handshake, and the first candidate that proves to be the right stage carries the link. `daemon/net/paths.py`. The listener is dual-stack and does not die when a stranger connects.

The same machinery handles a switch: every machine on it has a link-local address on the same wire, and the handshake is what tells the right peer from its neighbours.

**What is classified how.** A physical Ethernet port is `wired`; a Thunderbolt or USB4 bridge is `wired`; Wi-Fi is `wireless`; Tailscale, WireGuard and other tunnels are `tunnel`; Docker bridges, veth pairs and hypervisor host-only networks are dropped.
The interface that reaches the orchestrator is never dropped, because a VM's NIC fails every "physical" test and is still the only way in.
A port with no cable in it is not advertised, and the heartbeat re-registers within 30 s when a cable is plugged in or pulled.

### Per operating system

| | Link-local on a bare cable | What the worker needs |
|---|---|---|
| **Windows 10/11** | `fe80::` on every adapter, and APIPA `169.254/16` after DHCP times out | an inbound firewall rule for TCP ports 47599-47620, added once by the installer with admin; a cable with no gateway is an "Unidentified network" in the Public profile, which blocks inbound by default |
| **macOS 13+** | self-assigned `169.254` and `fe80::` | run as a launchd daemon: macOS 15's Local Network Privacy prompts for link-local traffic from anything else |
| **Linux, systemd-networkd** | `fe80::` kept, `LinkLocalAddressing=ipv6` is the default | nothing |
| **Linux, NetworkManager** | the default wired profile keeps retrying DHCP and drops the address between attempts (seen 2026-09-24: `Cannot assign requested address`) | once, without sudo: `nmcli con add type ethernet ifname <port> con-name dscp-cable connection.autoconnect no connection.permissions user:$USER ipv4.method link-local ipv6.method link-local`, then `nmcli con up dscp-cable` with the cable in |
| **Linux, unmanaged port** | the kernel assigns `fe80::` when the link is up | nothing |

`dscp-worker net` prints what a machine would advertise and which cables a link-local peer could be reached through.
It is the first thing to run when a cable is plugged in and the pool does not seem to use it.

### Ports

| Port | What | Direction |
|---|---|---|
| 8000 / 47615 | the orchestrator (plain HTTP) | workers dial it; it binds one dual-stack socket for `--host 0.0.0.0` or `::` |
| 47616 | orchestrator pinned TLS control | workers dial it using pinned certificate |
| 47617 | coordinator HTTPS join page | browsers and invited users connect to claim invitations |
| 47599 | link probes | every worker listens while it runs |
| 47600 + j | the data plane, boundary `j` | the stage the planner chose listens |
| 47620 | a peer outer sync's exchange ([`PEER_SYNC.md`](PEER_SYNC.md)) | every member listens for the length of one exchange |

The orchestrator's dual-stack socket matters: uvicorn's `::` goes through asyncio, which sets `IPV6_V6ONLY` and refuses every IPv4 client, and `0.0.0.0` refuses the link-local address a cable reaches it by.

## The data plane itself (D30)

Once a path is chosen, a boundary is one TCP connection carrying `!QBI` frames (`daemon/net/wire.py`), and tensors go as **kind 4, raw**: a binary manifest of names, dtypes and shapes, then each tensor's bytes, 64-byte aligned.
The sender's one copy is the device-to-host copy it needs anyway; the receiver reads into one buffer and hands out views.
Measured with `scripts/ops/bench_wire.py` (two processes, loopback, node-a): a 4 MB activation encodes in 42 us instead of 2153 us, and the channel moves 1.35-2.0 GB/s instead of 0.84-1.09.
That is above what any laptop cable carries except USB4, so on a real cable the link, not Python, is the limit.
That script runs both ends on one machine, so it cannot see a link; `scripts/ops/link_check.py` measures one between two machines with the same frames, and is what O11 runs.

An inference hop is latency, not bandwidth: one position down, one token id back.
Its protocol cost is about 0.2 ms a round trip against 22-24 ms of compute per token in the cable harness, so it is not what a faster protocol could win back.
What can hurt it is Wi-Fi queueing when the cable is absent, so inference links are marked DSCP AF41, which RFC 8325 maps to Wi-Fi's video queue (`wire.mark_interactive`). Training links are not marked: bulk traffic marked as video would push everyone else on the access point behind it. O12 asks whether campus access points honour the mark.

QUIC, MPTCP, RDMA, kernel bypass, io_uring, NCCL and BBR were each considered and rejected; D30 says why for each.

## Measuring links

The planner has consumed measured link throughput since Spike 1, and nothing outside the tests ever produced one.
Now every worker runs a probe listener on 47599, and while it is **idle** it asks `GET /workers/{id}/probe-targets` who is due.
The orchestrator never offers a peer that holds a stage of a planned or running job, and never a pair measured in the last ten minutes.
The prober tries the peer's addresses in the same order a stage would, sends 1 MB, then 16 MB if that ran above 40 MB/s, then 64 MB above 400 MB/s, and reports `POST /workers/link` with MB/s and which address carried it.
So a probe over Wi-Fi costs a megabyte of somebody's airtime and a probe over a cable is accurate.
The listener checks an HMAC of the prober's node id under a pool-wide probe secret handed out at registration, and names itself back, so a wrong machine on a shared wire is skipped rather than measured.

`GET /workers/links` lists every measurement and the **wired islands** they form: the machines joined to each other by measured wired links.

## Planning inside islands

`_build_groups` used to fill groups round-robin by capability, which could put one end of a cable in each of two groups and send every activation through the air.
Now a machine with a measured wired link (60 MB/s or more, well above any Wi-Fi Spike 1 measured) to some group's members joins that group.
If that arrangement cannot hold the model, the planner warns and falls back to the round-robin, because two weak machines on one switch may not fit what a mix would.
A pool with no cable, or no measurements, plans exactly as before.

## The heavy path to the orchestrator

With G > 1 the traffic that dominates is the outer step: every group's shard up and the averaged slice back.
`GET /endpoints` names every address the orchestrator answers on, with a per-process instance id.
At registration a worker keeps the one it reaches **through its own wired interface** (link-local through a local zone, or a routed address whose route leaves through the cable), checks that the instance id matches, and sends sync uploads, sync fetches and checkpoint uploads there.
Anything else, and any transport failure, goes the usual way.
Over TLS, pinning the certificate key (D37, `worker/src/pin.rs`) allows direct connections across IP addresses and cable routes without DNS hostname restrictions.

## Inference over the pipeline

`mode: "generate"` with `prompts`, `max_new_tokens` and `temperature` serves a model split across machines.
Each stage keeps a KV cache for its own layers, so per token a boundary carries one position's activation forward (`hidden_size` x 2 bytes) and one token id back.
That is latency-bound: the cable helps by cutting the round trip, not by moving more bytes.
The answers come back in the job's `progress.outputs` with tokens, time to first token and tokens per second, and survive an orchestrator restart.
Sliding-window architectures are refused, because a single-token step past the window would need a mask this path does not build (`daemon/models/generate.py` explains).

## What was verified

`scripts/ops/netns_pair.py` builds two machines out of rootless network namespaces on one laptop: a shared bridge standing in for Wi-Fi, and a veth pair with **no IPv4 at all** as the cable - exactly what a bare cable has.
It runs the real orchestrator, two real `dscp-worker agent` processes and their trainers on the laptop's GPU, and checks from outside.

`--scenario pipeline`, orchestrator on the LAN (2026-09-23, all seven pass):

- each worker advertised its cable address as `wired`, link-local;
- idle probes found one wired island, 6.7-9.5 GB/s over the veth;
- a two-stage SmolLM2-135M pre-train from random init dialled over the cable, `[fe80::...%7]:47600`, loss 11.28 to 6.30 in 12 steps;
- a two-stage SmolLM2-360M LoRA fine-tune dialled over the cable, loss 0.98 to 0.064;
- a two-stage SmolLM2-360M inference job dialled over the cable and generated **exactly** the text the same model generates greedily on one process;
- with the cable pulled, the next job fell back to the LAN on its own, with losses bit-identical to the cabled run.

`--scenario compare` (2026-09-24, all four pass) runs `scripts/ops/cable_compare.py` the way two people would: a two-stage pre-train and a two-stage inference over the cable, the cable pulled at both ends, the same two again. Both ran over the cable and then both off it, the orchestrator's record of each boundary's path agreed, and the inference answers were identical on both paths.

`--scenario sync`, orchestrator on machine A as with two laptops (all four pass): B found the orchestrator over the cable, and all five of B's outer-sync requests arrived from its cable address, with both outer steps applied.

**What it does not show is speed.** Both veths run at memory speed.
Shaping is possible after all: the kernel loads `sch_tbf` for an unprivileged namespace on demand (checked 2026-09-30), and `scripts/ops/netns_switch.py` uses it for a gigabit switch (below).
Throughput on a real cable is still O11's to measure.

Two defects surfaced on the way and are fixed: a multi-group job with no dataset never synced (the trainer was never told how many groups there were), and the orchestrator bound to `::` refused IPv4.

## What is not done

- **Two physical laptops and a real cable, end to end.** O11. The link itself is measured (2026-09-24: 0.11 ms and 58 MB/s each way, 585 MB intact); DSCP's own jobs over it are not yet. The procedure is [`../reference/CABLE_TEST.md`](../reference/CABLE_TEST.md).
- **Windows and macOS binaries.** The networking code is portable (`netdev`, `socket2`, dual-stack stdlib sockets) and the release is a static Linux x86_64 binary. A Windows build needs its installer to add the firewall rule; macOS needs a launchd daemon, and training there needs MPS, which is v2 (D3).
- **Link probes while training.** Deliberately off: a probe over Wi-Fi competes with a running pipeline for the air.
- **Peer-to-peer outer sync.** Built on 2026-09-30 under `sync_path: "auto"` (D34, [`PEER_SYNC.md`](PEER_SYNC.md), `worker/src/peer.rs`), allowing direct ring exchange on TCP 47620.
- **Batched or streaming inference.** Streaming inference is built under `/v1/chat/completions` (`daemon/api/openai.py`, D37); continuous batching across parallel prompts remains future work.
- **A link that survives its cable mid-job.** A pulled cable breaks the running job's link as any broken link does; what is verified is that the *next* job takes the other path (`netns_pair.py`). Resuming the same connection over Wi-Fi (what QUIC calls migration) would need sequence numbers and a replay buffer in `Channel`, and has not been needed yet.

## Knobs

| Variable | Effect |
|---|---|
| `DSCP_WIRED_IFACES=a,b` | treat these interfaces as cables whatever they look like (a veth in a test, an oddly labelled USB adapter) |
| `DSCP_SKIP_IFACES=a,b` | never advertise these |
| `DSCP_VRAM_LIMIT_GB=n` | offer at most this much free VRAM: a lab machine whose owner keeps part of the card, or two workers sharing one GPU |
| `DSCP_PROVISION=0` | an agent with no runtime does not install one before it joins (4.4); for a home whose runtime is placed by hand, and the tests |
| `DSCP_GPU=i` | use this card only, by `nvidia-smi`'s index or its UUID: the probe, the guard and every program the worker starts see that card and no other (O15); a card that is not there is refused, naming the ones that are; a card after the first also takes a block of ports 30 higher per card, a home `~/.dscp-gpu<k>` and the name `<host>-gpu<k>` (O15 step two, `reference/DEPLOYMENT.md`) |
