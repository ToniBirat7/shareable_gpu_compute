# Wired links: what a cable changes, and what it does not

Research notes, 2026-09-23.
**Update, later the same day:** the gaps in §6 and the averaging loop in §5 are built and closed, as D28 and D29; what was built and how it was verified is [`../design/HYBRID_NETWORK.md`](../design/HYBRID_NETWORK.md).
The rest of this document is the analysis as written, which remains the reason for the design.
**Update, 2026-09-24:** the first real cable was measured; §10 redoes the arithmetic with those numbers and says what a better link would and would not open.
It answers one question: if some or all of the pool is connected by cable instead of campus Wi-Fi, what grows, and what is still in the way?

Labels: **[M]** measured and published, **[R]** measured on this pool, **[A]** arithmetic, **[C]** read from this repo's code.

---

## 0. The short answer

**A cable raises the network ceiling 4x to 40x, and it changes how the network scales.**
On Wi-Fi every link in the pool shares one radio channel's airtime.
Adding a group slows every other group down.
A switch gives each machine its own full-duplex port, so the total bandwidth grows with the number of machines.

**It does not change how many FLOPs a model needs.**
Pre-training from scratch is still capped at 1-2B (D21).
A 20-30B model from scratch is still hundreds of years on this pool, with or without a cable.

**For each workload, the cable does something different:**

| workload | on Wi-Fi today | with a switched 1 GbE segment |
|---|---|---|
| Pre-train 1-2B in a 3-stage pipeline | network-bound: the GPU is busy 18-49% of the time **[A]** | compute-bound with ~4x headroom **[A]** |
| QLoRA 32B, one group | compute and network roughly equal (0.8-2.2x) **[A]**, fragile under jitter | 19x headroom **[A]** |
| QLoRA 32B, several groups on one access point | groups share the airtime, so the margin divides by the number of boundaries | each port is independent |
| Full fine-tune, churn-bound ceiling | 8B (`SCALE_DIRECTION.md` §4) | 33B, still VRAM-bound: ~171 GB with 8-bit Adam |
| Pre-train 20-30B | 285-350 years on three GPUs | the same |

**Three things in the software would stop the pool from using a cable well today**, and none of them is the cable (§6):

1. Nothing measures links automatically.
2. The planner forms groups without looking at links.
3. The outer step is an interpreted Python loop that costs more than the bytes it averages.

---

## 1. What node-a actually has

Read from the machine on 2026-09-23 **[R]**.

| part | what it is | what it means for a link |
|---|---|---|
| model | Acer Nitro 5 **AN515-46** | the AMD (Rembrandt) Nitro 5, not the Intel one |
| CPU | Ryzen 5 6600H | |
| GPU | RTX 3060 Laptop, 6 GB, PCIe Gen 4, **x8 link** | about 12-14 GB/s from the GPU to RAM |
| RAM | 30 GB | tens of GB/s |
| built-in Ethernet | **Killer E2600, 1 GbE** (Realtek silicon, `r8169` driver), `enp3s0`, MTU 1500, currently unplugged | about 117 MB/s each way, simultaneously |
| USB-C | an **AMD USB4 host router**, generation 4, **one USB4 port**; `thunderbolt_net` is in the kernel | host-to-host networking to **one** other USB4 or Thunderbolt host |
| Wi-Fi | MediaTek MT7922, currently 5 GHz, 40-80 MHz, PHY 360/780 Mbit/s | Spike 1 measured 9.8-26.6 MB/s |

**Correction to the pasted guidance** that prompted this document.
It said an AMD Nitro 5 has only a USB 3.2 Gen 2 USB-C port.
This one has USB4: the NHI controller and a `usb4_port` are both present.

**From VRAM to the wire, the network card is the only slow step.**
The path is GPU to host RAM over PCIe (about 12-14 GB/s), then RAM to the kernel's socket buffer, then the network card.
Every step before the card runs at 10 GB/s or more.
The card runs at 0.117 GB/s on 1 GbE and 0.29 GB/s on 2.5 GbE, so it is the limit by one to two orders of magnitude.
USB4 is the one case where that might stop being true.
At about 1 GB/s or more, the CPU cost of our own framing could matter: the `!QBI` header with CRC-32, and the copy out of torch.
**That is unmeasured.**

---

## 2. The link options, realistically

Figures below are for sustained TCP, which is what the data plane uses (D7).
Link rates are not throughput: Spike 1 measured Wi-Fi at 50-60% of its negotiated rate.

| link | sustained, each way | full duplex? | latency | how many machines | cost |
|---|---|---|---|---|---|
| campus Wi-Fi (Spike 1) **[R]** | **9.8-26.6 MB/s**, and **shared** by everything on the channel | no, one channel's airtime | p50 3.3 ms, p99 18-32 ms, max 75 ms | any | none |
| 1 GbE through a switch | ~117 MB/s | yes | ~0.1-0.3 ms | one switch port each | ~$15 for a 5-port switch, ~$3-5 per Cat6 cable |
| 2.5 GbE through a switch | ~280-295 MB/s | yes | ~0.1-0.3 ms | one switch port each | 2.5 GbE switch plus a USB adapter on every machine without a 2.5 GbE port |
| USB4 / Thunderbolt host-to-host | roughly 1-2.5 GB/s, unverified (§2.1) | yes | tens of microseconds | **two machines per cable**; node-a has one USB4 port | one 40 Gbps USB-C cable, under 1 m passive |

### 2.1 USB4 host-to-host

**Not verified against a published source in this pass.**
The web research that was meant to fill this section was stopped before it reported, so every figure here comes from general knowledge.
Each one is marked, and O11 measures the ones that matter.

- **Both ends must be USB4 or Thunderbolt 3+ hosts.** A plain USB 3.x port cannot network host-to-host over an ordinary cable. node-a qualifies, and nothing else in the pool is known to.
- **One cable joins two machines.** node-a has one USB4 port, so it can reach exactly one peer this way. That makes USB4 a two-machine link, not a fabric.
- **The link rate is 40 Gbps, and TCP gets well under that.** Commonly reported figures sit roughly in the 10-20 Gbps range (about 1.2-2.5 GB/s), depending on the host controller, the kernel and the number of streams. *Unverified.* The §4 table assumes 1 GB/s, which is the cautious end.
- **Passive 40 Gbps cables are short**, under about a metre. *Unverified.*
- **AMD-to-Intel interoperability** is what the USB4 specification promises. *Untested here.*
- **Linux names the interface `thunderbolt0`** once `thunderbolt_net` loads and both hosts authorise each other. node-a's domain security level is `user`, so the peer has to be approved (for example with `boltctl`).

### 2.2 What each option means for our three machines

- **node-a** (this laptop) has 1 GbE built in and one USB4 port.
- **node-b** is a friend's laptop, also an RTX 3060 Laptop 6 GB.
  Its Ethernet and USB-C capabilities are not recorded anywhere; ask before buying anything for it.
  We have no sudo there, and the standing rule is nothing destructive.
  Configuring an address on its wired interface needs its owner.
- **node-c** is a **VM** on an office host, with the RTX 5070 passed through.
  A cable plugs into the **host's** network card, and the VM only sees it if the host bridges it in.
  We have no sudo on the VM and no access to the host.
  **node-c cannot be wired without whoever administers that host**, and it cannot use USB4 host-to-host at all.

So USB4 is a two-machine option that only node-a can currently use.
The practical bench is **a switch and 1 GbE**, which node-a has built in.

---

## 3. Why a switch changes the scaling law, not only the constant

Spike 1 recorded the two laptops on **different channels** (5220 and 5785 MHz), so the air was not even shared between those two.
In a real department it will be.

On Wi-Fi, every transmission on a channel takes turns.
A pipeline's forward activations and backward gradients take turns with each other, and with every other group's boundaries on the same access point, and with everyone else in the room.
**Total capacity is fixed per access point.**
Adding groups divides it.

On a switch, every port is a separate full-duplex link, and even a cheap unmanaged switch forwards every port at line rate at once.
**Total capacity grows with the number of machines.**
Activations going one way and gradients coming back use separate wires in the same cable.

This is the property the rest of this document depends on.
On Wi-Fi, the pool gets **slower per group** as it grows.
On a switch, it does not.

---

## 4. The pipeline: one formula, three workloads

For one pipeline boundary, divide the stage's compute time by the time its traffic takes on the wire.
The batch size cancels, which is why this ratio is a property of the model and the link and not of the job **[A]**.

With `l` layers per stage, hidden size `h`, link throughput `B` and effective compute `F`:

- **Compute per stage per step** is `6 * (12 l h^2) * T / F` for pre-training, or about `4 *` instead of `6 *` for LoRA, over `T` tokens.
- **Traffic per boundary per step** is `2 T h` bytes of bf16 activations one way, and the same again of gradients back.
- **An interior stage has two boundaries**, which the golden run measured: 503.3 MB against 251.7 MB at the ends.

So, for an interior stage:

| | full-duplex wire | Wi-Fi (both directions share airtime) |
|---|---|---|
| pre-training | `18 l h B / F` | `9 l h B / F` |
| LoRA | `12 l h B / F` | `6 l h B / F` |

A ratio of 1 means the network takes as long as the compute.
A pipeline needs a margin above 1, because Spike 1's p99 latency is 10x its median and one late micro-batch stalls every stage behind it (the straggler "domino effect" in `FEASIBILITY_REALITY_CHECK.md`).

`F = 8 TFLOPS`: a sustained bf16 figure for an RTX 3060 Laptop, about a third of the 20-26 TFLOPS peak in `SCALE_DIRECTION.md` §1.

| workload | Wi-Fi 9.8 MB/s | Wi-Fi 26.6 MB/s | 1 GbE | 2.5 GbE | USB4 at 1 GB/s |
|---|---|---|---|---|---|
| **Pre-train 1.7B**, 3 stages (SmolLM2-1.7B: `l=8, h=2048`) | **0.18** | **0.49** | 4.3 | 10.7 | 37 |
| Pre-train 362M, 2 stages (`l=16, h=960`) | 0.17 | 0.46 | 4.0 | 10.0 | 35 |
| **QLoRA 32B**, 3 stages (Qwen3-32B: `l=21, h=5120`) | 0.79 | 2.2 | 19 | 47 | 161 |

The 362M row is an interior-stage figure. A 2-stage pipeline has only ends, which carry half the traffic, so its real margin is twice this.

**What the table says:**

- **Pre-training at 1-2B is the workload the cable unlocks.**
  On Wi-Fi a 3-stage pre-training pipeline runs at 18-49% of its compute speed, and that is with the channel to itself.
  At 1-2B the model does not fit on one 6 GB card (weights, gradients and 8-bit Adam are about 6 bytes per parameter), so these pipelines cannot be avoided.
  1 GbE gives it a 4x margin, and 2.5 GbE gives 10x.
- **Big-model QLoRA already survives Wi-Fi, barely.**
  This is SWARM's square-cube law: compute grows as `h^2`, traffic as `h`, so bigger models hide the network better.
  The cable turns a 1-2x margin into 19x, which is what makes it survive jitter and a second group on the same access point.
- **The measured golden run agrees.**
  Qwen3-4B, three stages over Wi-Fi: 5.39 s per step, 10.5 MB per boundary per step each way (251.7 MB over 24 steps), and all three stages within 75 ms of each other.
  That run was compute-bound, which is what this table predicts for a LoRA-shaped workload at that size.

**The ratio is a model of the steady state, not a measurement.**
It ignores the pipeline bubble, which a cable does not change, and it takes `F` as a constant.
O11 in the register measures it.

---

## 5. The outer step: the cable helps less than it looks

DiLoCo's outer step runs through the orchestrator.
Each stage of each group uploads its weights over HTTP, the orchestrator averages them by name, and every group downloads the result **[C]** (`daemon/models/diloco.py`).
While this happens, every trainer is waiting for it, up to its sync timeout **[C]** (`worker/trainer.py`, `outer_sync`).

O2 measured this outer step on one machine: **105 s of the 108 s at 362M and two groups is the averaging loop**, at 290 ns per parameter, growing as about `G^0.72`, and 3 s is bytes **[R]**.
That model predicts 173 s at four groups, against the 178.5 s measured.
**Since D29 the loop is numpy: 9.2 s at two groups and 22.0 s at four [R]**, so the bytes below are now most of what is left.

Moving `2 x G x (bf16 model)` through the orchestrator's one network card, at each link speed, against that loop **[A]**:

| model, groups | averaging loop | bytes on Wi-Fi 26.6 MB/s | bytes on 1 GbE | bytes on 2.5 GbE |
|---|---|---|---|---|
| 362M, G=2 | **105 s** [R] | 109 s | 25 s | 10 s |
| 362M, G=4 | **173 s** (178.5 s measured) | 218 s | 50 s | 20 s |
| 1.7B, G=2 | **493 s** | 511 s | 116 s | 47 s |
| 1.7B, G=3 | **660 s** | 767 s | 174 s | 70 s |

Two things follow:

1. **On a cable, the outer step is almost all the Python loop.**
   At 1.7B with three groups it is about 14 minutes (660 s of loop and 174 s of bytes).
   That is longer than the inner compute it synchronises: 50 steps at about 7 s each is roughly 6 minutes.
   So the GPUs would sit idle for more than half the wall clock.
   **Fixing the loop is the prerequisite for getting any value from the cable at 1-2B.**
   It is the same finding as O2, and it now matters more.
2. **After the loop is fixed, the orchestrator's single network card becomes the limit**, because every group's traffic passes through it.
   On a switch, every worker has its own port.
   If the stage-`s` workers of every group averaged among themselves in a ring, each would move `2 * (S/P) * (G-1)/G` bytes over its own port: about **13 s at 1.7B, G=3, P=3, on 1 GbE**, against 174 s through the hub.
   This matters only on a switched segment.
   On Wi-Fi every ring hop shares the same air, so it buys nothing.

The fix for the loop has two shapes, and choosing between them is a decision rather than an optimisation (see O2 and D26):

- **Vectorise it on the orchestrator.**
  numpy over the same streamed chunks keeps memory flat and takes the loop from minutes to seconds.
  D26 excludes a second backend **language**, not numpy.
  But the orchestrator has deliberately carried no tensor library, and node-c has 7 GB of RAM.
- **Move the averaging onto the workers**, who already hold torch and a GPU.
  This is the ring above, and it only pays off on a switch.

---

## 6. What DSCP needs in order to use a cable

Read from the code on 2026-09-23 **[C]**.

### Works today, unchanged

**An all-wired bench needs no code change.**
`local_address_towards()` (`worker/src/client.rs:434`) asks the kernel which local address routes to the orchestrator, and registers that address.
Point every worker's orchestrator URL at the orchestrator's **wired** address, and every worker registers its wired address.
Stage-to-stage traffic (port 47600 and up) and the outer sync (port 8000) then both go over the cable.
Wi-Fi keeps the default route for the internet and the dashboard.

**The wired interface must not get a gateway.**
Without one, the kernel sends only the wired subnet's traffic over it, and everything else stays on Wi-Fi.
node-a's `ufw` currently admits `192.168.10.0/24` on 47600-47620.
The wired subnet needs the same rule, plus 8000 on whichever machine runs the orchestrator.

### Gaps, in the order they would bite

All four are closed as of 2026-09-23 (D28, D29; `../design/HYBRID_NETWORK.md`). Kept as written, because they are the reasons for the design.

1. **Nothing measures links automatically.**
   `POST /workers/link` exists, and `_order_by_link` and `_link_owners` consume what it records.
   But outside the tests nothing posts to it: every link measurement so far was posted by hand.
   So the planner cannot tell a cable from Wi-Fi.
   **Needed:** the worker times a short TCP burst to each peer on the data port and reports it.
   The planner already knows what to do with the answer.
2. **A worker advertises exactly one address.**
   The address is the one that routes to the orchestrator.
   In a mixed pool, where some machines are wired and some are Wi-Fi only, a wired machine registered by its `10.x` address cannot be reached from a Wi-Fi-only peer.
   And a wired machine registered by its Wi-Fi address sends its pipeline traffic over Wi-Fi.
   **Needed:** register every usable interface address, and let the planner pick one per pair.
   A `DSCP_HOST`-style override, as the pasted guidance suggests, is a one-address stopgap for a bench, not the fix.
3. **Groups are formed by VRAM, not by locality.**
   `_build_groups` (`daemon/scheduler/topology.py`) anchors each group with a Tier 1 machine, then fills it by `(usable_gb, tflops)`.
   A group can straddle a cable and the air, and then runs at the air's speed.
   **Needed: wired islands**, described next.
4. **The outer step's averaging loop** (§5).

### The architecture this points to: wired islands

D6 already separates the two kinds of traffic: activations only within a group, DiLoCo between groups.
A cable maps onto that split exactly.

```
   island 1: lab bench, 1 GbE switch           island 2: another room, own switch
   +-------------------------------+           +-------------------------------+
   | group 0: stage0-stage1-stage2 |           | group 2: stage0-stage1-stage2 |
   | group 1: stage0-stage1-stage2 |           |                               |
   +---------------+---------------+           +---------------+---------------+
                   |                                           |
                   +---------- Wi-Fi / campus LAN -------------+
                         DiLoCo outer sync only, every H steps
                         (and ring-averaged inside each island)

   Wi-Fi-only laptops: P=1 groups when the model fits one card, otherwise idle for that job
```

- **A pipeline never crosses the air.**
  Every boundary of a group sits inside one island, so it runs at switch speed.
- **Only the outer sync crosses between islands**, and DiLoCo is designed to tolerate a slow link there.
  That is the whole point of the method.
- **Wi-Fi-only machines are still useful** as single-stage groups, whenever the model fits one card.
  That covers pre-training up to about 300-500M on 6 GB cards, and LoRA with a quantised base that fits.
- **Hybrid wired and wireless is exactly this.**
  Each machine is dual-homed: the cable carries the data plane, and Wi-Fi keeps the default route, the portal and the internet.

That would be a new decision, not a change to D6.
If the bench confirms it, it is proposed as D28.

### Not worth doing

- **Jumbo frames (MTU 9000).** The pasted guidance says they cut CPU by 6x. They do cut the packet count by 6x, but the network card's offloads (TSO/GRO) already batch packets, so CPU savings are much smaller than that. One machine with a mismatched MTU breaks large transfers in a way that looks like a hang. Leave it at 1500 unless an O11 measurement says otherwise.
- **A daisy chain with the middle laptop routing.** It fixes the pipeline order to the cable order. D17's elasticity needs any machine to be able to take any stage, so a star through a switch is the only topology that fits it.
- **Three-way USB4 mesh.** node-a has one USB4 port, and node-c is a VM.

---

## 7. The claims in the pasted guidance, checked

| claim | verdict |
|---|---|
| Spike 1's Wi-Fi numbers (9.8-26.6 MB/s, 3.99 s against 4.10 s) | **correct**, quoted from `SPIKE1_RESULTS.md` |
| 1 GbE ~115 MB/s, 2.5 GbE ~285 MB/s, full duplex, sub-ms latency | **correct** as orders of magnitude: they are the textbook TCP goodput for those line rates. O11 measures them on our hardware |
| Nitro 5 has a Killer E2600 port | **correct** for this machine |
| "AMD Nitro 5: USB-C is USB 3.2 Gen 2" | **wrong for the AN515-46**, which has USB4 |
| USB4 at 1,500-2,800 MB/s | **the optimistic end**, and unverified (§2.1). It also joins only two machines |
| "270 MB outer sync: 28 s on Wi-Fi, 2.3 s on 1 GbE" | **misleading.** The outer step is 97% an averaging loop that no cable touches (O2) |
| "Works over cables without code modification" | **true for an all-wired bench**; false for a mixed pool (§6, gaps 1-3) |
| 30B QLoRA in 19.4 GB, fits 2-3 stages | **correct**, from `SCALE_DIRECTION.md`. On 6 GB cards it needs 4-5 stages, not 3 |
| QLoRA 34B on 50M tokens in 2-5 days on three GPUs | **correct as quoted**, from `SCALE_DIRECTION.md` §3 |
| Pre-training 30B is impossible | **correct**, by three independent routes (`SCALE_DIRECTION.md` §3) |
| "3 groups x 3 stages of 30B at 30,000+ tokens/s" | **wrong by about 100x.** See the arithmetic after this table |
| "Wi-Fi decode 2-3 tokens/s, wired 15-25 tokens/s" for 30B | **wrong at both ends.** See the arithmetic after this table |
| "Jumbo frames reduce CPU 6x" | **overstated** (§6) |

The 30,000 tokens/s claim: LoRA costs about `4N` FLOPs per token, or about `5.3N` with recompute.
For a 32B model that is 1.3-1.7 x 10^11 FLOPs per token.
A group of four RTX 3060 Laptops sustains about 3 x 10^13 FLOP/s, less the bubble.
That is on the order of **100-200 tokens/s per group**.
The published figure is 434 tokens/s for Yi-34B QLoRA on two RTX 3090s **[M]**, and a 3060 Laptop is well under half a 3090.

The decode claim: this project trains, and serving is not one of D21's workloads.
Decode is limited by memory bandwidth.
Every token reads every weight once, and the stages run one after another.
For about 18 GB of 4-bit weights on laptop GPUs with roughly 300 GB/s each, that is **at least ~55 ms per token before any network**, so at most about 18 tokens/s in theory and less in practice.
Wi-Fi adds about 3 ms per hop at the median, and tens of milliseconds at p99.
A cable removes the stalls and speeds up prompt processing (`prefill`), but it does not multiply decode speed 5-10x.

---

## 8. Scope, restated

| | before a cable | with wired islands |
|---|---|---|
| Largest model pre-trained from scratch | 1-2B by compute (D21); in practice a network-bound pipeline | **1-2B by compute, at compute speed**: the cable turns the arm of D21 that was network-bound into one that is compute-bound |
| Pipeline depth (L3) | 4-6 stages | re-opened: pipelines deeper than 6 stay compute-bound on 1 GbE for QLoRA-sized stages. The bubble, not the link, becomes the reason to stay shallow |
| LoRA 7-40B | fits, compute-bound for one group | fits, and several groups per room stop contending |
| Full fine-tune, churn-bound | 8B | 33B, then VRAM-bound: roughly 30+ 6 GB cards for a 30B |
| Pre-train 20-30B | no | no |
| Machines per room that help each other | limited by one access point's airtime | limited by switch ports |

**The honest headline:** a cable does not make this pool train bigger models from scratch.
It makes the models D21 already allows train at the speed of their GPUs, and it makes a room full of machines add up instead of competing for air.

---

## 9. What would settle it

O11 in `RESEARCH_REGISTER.md`: a three-step measurement on a switched bench, which comes before any code.
The roadmap's Sprint J lists the software changes, gated on O11's answer.

---

## 10. After the first real cable (2026-09-24): what a better link opens

### 10.1 What was measured

`scripts/ops/link_check.py` between node-a (Killer E2600, `r8169`) and a student's Arch laptop (`enp43s0`, a built-in PCIe port by its name), one Ethernet cable, IPv6 link-local, no configuration **[R]**:

| | direct cable | Wi-Fi, same laptops, same hour |
|---|---|---|
| round trip, 64 B, median | 0.109 ms | 3.16 ms |
| round trip, 4 KB (one inference hop), median / p99 | 0.356 / 0.911 ms | 5.62 / 64.9 ms |
| each way | 58.0 up, 57.9 down MB/s | 14.4 up, 6.0 down MB/s |
| data | 585 MB, every CRC matched | intact |

Two things in that row are not yet explained, and both decide what to buy:

- **Both ports reported 100 Mb/s and carried 464 Mb/s.** Ethernet runs at fixed rates (10, 100, 1000 Mb/s, then 2.5, 5, 10 Gb/s). A bad or old cable makes a gigabit port fall back to 100 Mb/s, which carries at most about 11.8 MB/s; it cannot produce 464 Mb/s. So the link was running at 1000 Mb/s and the 100 was a stale reading.
- **464 Mb/s is about half of gigabit, the same in both directions.** A cable cannot cause that either. The candidates are on the machines: the network card's power saving (ASPM, Energy-Efficient Ethernet), the CPU clock on a laptop, the driver, or the measuring tool. `iperf3` over the same cable tells a slow link from a slow laptop in one minute: about 940 Mb/s means the link is fine and the limit is elsewhere.

**So a new cable is not the first thing to buy.**
Cat5e is specified for gigabit, and for 2.5 Gb/s too at up to 100 m.
Cat6 is worth having for the margin, not to fix this measurement.

### 10.2 The ratio, with measured links

§4's compute-to-network ratio at an interior pipeline stage, with the links as measured and as specified (above 1 the network hides behind compute; below it the GPU waits) **[A]**, using §4's `F = 8 TFLOPS`:

| workload | Wi-Fi 6.0 MB/s (measured, down) | Wi-Fi 14.4 MB/s (measured, up) | cable 58 MB/s (measured) | 1 GbE 117 MB/s | 2.5 GbE ~290 MB/s | USB4 ~1 GB/s |
|---|---|---|---|---|---|---|
| **pre-train 1.7B**, 3 stages | 0.11 | 0.27 | **2.1** | 4.3 | 10.7 | 37 |
| pre-train 362M, 2 stages (ends carry half, so double) | 0.10 | 0.25 | **2.0** | 4.0 | 10.0 | 35 |
| **QLoRA 32B**, 3 stages as in §4 | 0.50 | 1.2 | **9.4** | 19 | 47 | 161 |

The ratio grows with layers per stage, so on 6 GB cards, where QLoRA 32B needs 4-5 stages rather than 3, its row is about 0.6-0.75 of this: still about 12-14 at 1 GbE.
The measured Wi-Fi was worse than Spike 1's range, so today's Wi-Fi puts 1-2B pre-training at 11-27% of its GPUs' speed, while even the cable at its unexplained half speed hides the network behind compute with a margin of 2.

### 10.3 What more bandwidth buys, and where it stops

**For a pipeline, past a margin of about 3-4 nothing more is gained.**
The step is then compute plus the pipeline bubble, and the bubble is a property of the schedule, not the link: with `P` stages and `M` micro-batches it is `(P-1)/(M+P-1)` of the step (20% at `P=3, M=8`), and no link speed removes it.
1 GbE already gives 1-2B pre-training that margin, and QLoRA 32B three times over.
**So 2.5 GbE and USB4 buy almost nothing for D21's pipelines.**

**Where bandwidth still pays is the traffic that is whole models, not activations:**

| traffic | what moves | Wi-Fi 14.4 MB/s | cable as measured, 58 MB/s | 1 GbE | 2.5 GbE |
|---|---|---|---|---|---|
| outer step through the orchestrator, 362M, G=2 (`2 x G x` bf16 model) [A] | 2.9 GB | 201 s | 50 s | 25 s | 10 s |
| same, 1.7B, G=3 | 20 GB | 24 min | 5.9 min | 2.9 min | 70 s |
| the averaging loop itself, after D29 | | 9.2 s at 362M, G=2 **[R]**; about 56 s at 1.7B, G=3 **[A]** by D29's measured 11.7x | | | |
| a 1.7B checkpoint or first weights, bf16 | 3.4 GB | 4 min | 59 s | 29 s | 12 s |
| a 32B base in 4-bit to one machine | ~18 GB | 21 min | 5.2 min | 2.6 min | 62 s |

Since D29 the loop is no longer the problem; the bytes through **one** network card are.
Every group's outer-sync traffic goes through the orchestrator's single port, so on a switch the hub port is the limit however many ports the switch has.
A ring among the workers, each averaging its share over its own port, would cut the 1.7B, G=3 case from about 174 s to about 13 s on 1 GbE (§5).
That is the software a switch makes worth building; on Wi-Fi it buys nothing, because every hop shares the same air.

**For inference across machines**, a token crosses every boundary in turn.
A 32B model split over 4 laptops has 3 boundaries: about 17 ms a token on today's Wi-Fi at the median (and a 65 ms stall on any hop's bad moment), about 1.1 ms on the cable.
Decoding that model needs at least about 55 ms a token of memory reads (§7), so Wi-Fi adds about 30% to every token, with stalls on top, and the cable about 2%.
It removes the stutter; it does not make decoding faster than the GPUs' memory allows.

### 10.4 What each step up opens

| link | machines it joins | opens | does not open |
|---|---|---|---|
| **Wi-Fi only** (today, measured) | any, sharing one channel | LoRA on models that fit one card; single-stage groups | fast 1-2B pre-training (network-bound at 11-27%); several pipelines in one room |
| **one direct cable** (measured, 2026-09-24) | **two** | a 2-stage pipeline at compute speed; a two-machine inference pipeline without stalls | anything needing 3+ stages: 1.7B pre-training needs 3 (about 6 bytes a parameter on 6 GB cards), QLoRA 32B needs 4-5 |
| **a gigabit switch** | as many as it has ports (5 or 8) | **every D21 workload at compute speed**: 3-stage 1-2B pre-training, 4-5 stage QLoRA 32B, several groups in one room without contending; the wired island D28 plans for | a faster outer step: that goes through the orchestrator's one port until a ring exists |
| **2.5 GbE** | same, but every machine needs a 2.5 GbE port (node-a's is 1 GbE; a USB adapter each) | a 2.5x faster outer step and model distribution | faster pipelines: they are already compute-bound at 1 GbE |
| **USB4 / Thunderbolt host-to-host** | **two** (node-a has one USB4 port, confirmed; the second laptop is unknown) | the fastest two-machine link; outer sync and weights between two machines in seconds | a fabric: a third machine cannot join; throughput unverified (§2.1), and above ~1 GB/s the CPU-side framing starts to count (D30) |

**None of them raises the ceiling on what can be trained.**
Pre-training stays at 1-2B by compute (D21); model size is set by the VRAM of the machines present, and a cable moves bytes, not memory.
A 20-30B model from scratch is still centuries on this pool (§0).

### 10.5 What to do, in order

1. **Find the missing half of gigabit before buying anything.** `ethtool` on both ports while the cable is in, and `iperf3` both ways (`../reference/CABLE_TEST.md`, *Link speed*). If iperf3 reaches ~940 Mb/s, the cable is fine.
2. **Then a gigabit switch, not a faster link.** It is what turns two machines into a room, and 3+ stages is what D21's workloads need. An unmanaged 5- or 8-port gigabit switch and Cat5e or Cat6 cables.
3. **2.5 GbE only when the outer step or model distribution is measured to be the bottleneck**, and after the ring outer sync, because until then the hub port caps it anyway.
4. **USB4 as an experiment**, not a plan: node-a and one other USB4 or Thunderbolt laptop. Check the other laptop first: `ls /sys/bus/thunderbolt/devices` lists a domain on one that has it.

### 10.6 The second pasted guidance, checked

| claim | verdict |
|---|---|
| The 58 MB/s is an old Cat5 cable, oxidised pins, or "a lower frequency" | **wrong**: Ethernet has fixed rates, and a bad cable falls back to 100 Mb/s (11.8 MB/s at most), not to 464 Mb/s (§10.1) |
| The friend's laptop uses a USB adapter with driver throttling | **wrong**: `enp43s0` names a PCIe device; a USB adapter is named after its USB path or its MAC |
| A Cat6 cable "will immediately" give 112-117 MB/s and under 0.08 ms | **unfounded**: nothing measured points at the cable, and cable category does not set a 0.1 ms round trip; software does |
| node-a has a Killer E2600 and one USB4 port | **correct**, confirmed from the hardware (§1) |
| 1.7B pre-training needs about 11 GB and 3 laptops; QLoRA 32B needs 4-5 | **correct**, from §4 and §7 |
| On 1 GbE the GPU "computes at 100%" | **wrong**: the bubble stays (20% at `P=3, M=8`) and the outer step goes through one port |
| 2.5 GbE gives "deep pipelines with zero bubble" | **wrong**: the bubble does not depend on the link (§10.3) |
| Wi-Fi is shared airtime; a switch gives every port its own full duplex | **correct** (§3) |
| 8-10 laptops on a switch train "as one massive cluster" | **true for pipelines, not for the outer step**, which goes through the orchestrator's one port until a ring exists |
| 4 hops of 0.36 ms against 5.6 ms for inference | **the right direction**; the token is still bounded by ~55 ms of memory reads for 32B (§7, §10.3) |
| USB4 host-to-host at 1.5-2 GB/s for $15 | **unverified** (§2.1), two machines only, and the second laptop's USB4 is unknown |
| A $3 cable and a $15 switch give "95% of the gains" | **unquantified**; the direction (switch first, faster links later) agrees with §10.5 |
| Pre-training 30B takes "150+ years" | **the same conclusion**; §0's figure is 285-350 years on three GPUs |


---

## 11. With no new hardware: what is worth optimising (2026-09-24)

The question after §10 was whether a custom transfer protocol would help.
It would not, and D30 measured why: the frame costs 42 us per 4 MB, bulk through `Channel` is 1.35-2.0 GB/s, and Python is under 1% of a generated token.
QUIC, MPTCP, RDMA and the rest change how bytes move, not how many there are; each was argued out there.
**What bounds a pipeline on a slow link is the number of bytes per boundary**, so that is what to cut.

### 11.1 Ranked, by what each buys on the links this pool actually has

| # | lever | buys | cost | state |
|---|---|---|---|---|
| 1 | **int8 activations and gradients at the boundary** (D32) | 1.88x the ratio on every link, against bf16 | 0.3-3.4 ms a tensor on the GPU | **built, the default** since O14's timed Wi-Fi run (2026-09-29): 38.6% less time a step; quality measured on pre-training and LoRA (below) |
| 2 | int8 or 4-bit outer-sync shards | the outer step's bytes by 2-4x (§5) | measured to need neither error feedback nor a delta at int8 (D34) | **int8 built, the default** (D34; default since 2026-09-29): 0.53 of the bytes, inside the noise floor; a 135M pre-train over Wi-Fi a fifth to a quarter shorter |
| 3 | Peer outer sync inside a wired island | the hub port stops being the limit: ~174 s to ~13 s at 1.7B, G=3 (§10.3); at 362M on a shaped gigabit switch, 51-107 s through the hub against 6-9 s among peers, measured 2026-09-30 | a peer-to-peer reduce, per-worker failure handling | the gate measured in software; building (`../design/PEER_SYNC.md`) |
| 4 | 3-4 bit activations (TAH-Quant) or a subspace (Protocol Models) | another 2-4x, or 100x | Hadamard rotations and per-tile budgets; or an architecture change for pre-training | research. Only if a run is still network-bound with #1 on |
| 5 | A custom protocol, a native data plane | nothing measurable (D30) | a wheel per platform | rejected |

### 11.2 What #1 does to §10.2's ratio

Activations counted at bf16, as §4 does. int8 in blocks of 32 sends 0.53 of bf16's bytes, so each ratio grows 1.88x; a float32 run gains 3.6x.

| workload | Wi-Fi as measured (6-14 MB/s) | Wi-Fi 26.6 MB/s | this cable (58 MB/s) | 1 GbE |
|---|---|---|---|---|
| Pre-train 1.7B, 3 stages, bf16 | 0.11-0.27 | 0.49 | 2.1 | 4.3 |
| **the same, int8** | **0.21-0.51** | **0.92** | **3.9** | **8.1** |
| QLoRA 32B, 3 stages, bf16 | 0.50-1.2 | 2.2 | 9.4 | 19 |
| **the same, int8** | **0.94-2.3** | **4.1** | **18** | **36** |

On Wi-Fi, pre-training at 1.7B still waits on the network, but half as much; big-model QLoRA moves from marginal to comfortable.
**On this one cable, int8 takes pre-training to the knee** (§10.3: above 3-4, more bandwidth buys nothing), which is what a gigabit switch would otherwise be needed for with two machines.
It does not change §10.5's advice for three or more machines: a direct cable joins two.

### 11.3 How #1 was checked before it was offered

`scripts/ops/bench_boundary.py`, on node-a's RTX 3060.
SmolLM2-135M from random weights, 3000 steps of batch 4 x 512 (6.1M tokens of FineWeb-Edu), identical initial weights and batches; the model is cut inside one process and each cut rounds the activation forward and its gradient back exactly as the wire would.

| run | held-out loss |
|---|---|
| plain | 5.8768 |
| plain, another data order (noise floor) | 5.8795 |
| int8, 2 cuts | 5.8715 |
| int8, 5 cuts | 5.8728 |

Inside the noise floor, and no worse with more cuts.
Encoded error is about 0.8% of a tensor's norm on Gaussian data.
Then end to end in `netns_pair.py --scenario pipeline`: the same two-stage pre-training job, plain and int8, over the namespaced cable.
**Revised 2026-09-28: those numbers were for one scale per token, and on a pretrained model that was not free.**
Forward only at four stages, one scale per token cost SmolLM2-1.7B +0.028 held-out loss and SmolLM2-360M +0.013: trained models carry massive activations (41,216 at one cut, a typical token's peak about 60 times its median) and one scale per token rounds the rest of that token to zero.
One scale per 32 values measured -0.0000 and -0.0001, and is what ships.
With it, LoRA on SmolLM2-1.7B at nf4 (1000 steps on node-c's RTX 5070): 2.3787 plain, 2.3782 plain with another data order, 2.3788 int8 at four stages and 2.3788 at six.
What is still not established is step time on a real slow link, which is O14's last half.
