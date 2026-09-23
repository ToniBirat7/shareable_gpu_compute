# Wired links: what a cable changes, and what it does not

Research notes, 2026-09-23.
**Update, later the same day:** the gaps in §6 and the averaging loop in §5 are built and closed, as D28 and D29; what was built and how it was verified is [`../design/HYBRID_NETWORK.md`](../design/HYBRID_NETWORK.md).
The rest of this document is the analysis as written, which remains the reason for the design.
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
