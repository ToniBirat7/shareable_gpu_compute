# A machine that reaches the pool only through a relay

Written 2026-11-03, from the pilot week's first night and a reading of node-a's and node-c's NAT that day.
The question: what does a machine behind a relay cost a job, which of those costs this project can remove, and which are the network's to fix.
Register entry: O16 in [`RESEARCH_REGISTER.md`](RESEARCH_REGISTER.md).

## 1. What was measured

On 2026-11-01 node-a (home, RTX 3060 6 GB laptop) and node-c (office, RTX 5070 12 GB) ran the pilot's LoRA job on SmolLM2-1.7B, nf4, one group each, `sync_every 20`.
node-a reaches node-c through Tailscale's DERP relay in Bengaluru: about 0.5 MB/s and 127 ms round trip (`reference/INCIDENTS.md`).
node-a trained 30 s an interval and waited 80 to 136 s at the barrier; `barrier_idle.py` put the floor at 37% and node-a 36 points beyond it, where D35's criterion is 10.

Read on 2026-11-03 with `tailscale netcheck` on each machine:

| | node-a | node-c |
|---|---|---|
| Tailscale | 1.104.2 | 1.104.1 |
| `MappingVariesByDestIP` | **true** (a hard NAT) | false |
| `PortMapping` (UPnP, NAT-PMP, PCP) | none | none |
| Nearest DERP | Bengaluru | Bengaluru |
| `tailscale status` for the other | | `relay "blr"` |

A hard NAT gives each destination its own outside port, so node-c cannot guess where to send.
node-c's NAT keeps one port, and since the path is still relayed it presumably drops what it did not ask for, so node-a's packets are dropped too (an inference; the routers were not read).
Neither router offers port mapping, which is the one thing Tailscale would use by itself to get around both.

## 2. What crosses the link, per outer interval

D34's int8 layout is about 1.06 bytes a value (143 MB for SmolLM2-135M's upload).

| Workload | Sync, each way | At 0.5 MB/s (relay) | At 9 MB/s (node-a's Wi-Fi to node-c in the office, D34) |
|---|---|---|---|
| The pilot's LoRA on 1.7B (adapter about 18 MB in fp32, 4.5M values) | about 5 MB | about 10 s | under 1 s |
| Its checkpoint with Adam's moments, before A8 | 54 MB every 20 steps | about 108 s | 6 s |
| Pre-training 1B (D21) | about 1.06 GB | about 35 min | about 2 min |
| Pre-training 2B (D21) | about 2.1 GB | about 70 min | about 4 min |

Three readings of the table:

- **The pilot's wait was the checkpoint, not the sync.** 108 s of checkpoint against 10 s of sync each way is the 80 to 136 s measured. Lane A8 (`claude/sync-uplink-2`) sends a checkpoint after a successful sync at most every ten minutes, because a recovery resumes from that sync's global weights and the checkpoint adds only the moments. It is measured on a link shaped like this relay by `scripts/ops/netns_uplink.py` before it is merged.
- **LoRA over a relay is workable.** Ten seconds each way against 30 s of training is a cost, not a wall.
- **Pre-training over a relay is not.** A 1B sync takes longer than any interval this pool runs; D35's rates cannot hide a fixed cost larger than the interval. Today nothing stops the planner from giving such a machine a pre-training group: it weighs the links between a group's stages (`topology.py`, `slowest_link_mb_s`), not a machine's link to the coordinator, which every outer sync crosses.

## 3. What would remove the cost, by who can do it

### 3.1 The network: a direct path (the owner's)

Tailscale tries a direct path first, then a peer relay, then DERP ([Connection types](https://tailscale.com/docs/reference/connection-types), [Peer relays](https://tailscale.com/docs/features/peer-relay)).
Any one of these gives node-a and node-c a direct or near-direct path:

1. **Port mapping on node-a's home router** (UPnP or NAT-PMP switched on). Tailscale maps its own port and node-c can reach it; nothing is configured on either machine.
2. **One UDP port forwarded to node-c in the office** (41641 by default, [firewall ports](https://tailscale.com/docs/reference/faq/firewall-ports)). Then node-a's outbound packets meet a port that answers. This is the office network's administrator's decision.
3. **A peer relay** on any machine of the tailnet that can expose one UDP port to both: `tailscale set --relay-server-port=<port>` and a grant with `tailscale.com/cap/relay`; version 1.86 or later on the relay and on both ends, which both already are. A small VPS in the region would do, and is what `design/NETWORKING.md` already names for an institution (a self-hosted DERP); a peer relay carries UDP rather than DERP's TCP 443.

Each changes something outside this project, so each is the owner's word; the session log (`../reference/SESSION_LOG.md`) already lists "a direct Tailscale path, after the week".

**Chosen 2026-11-03, for after the week** (the owner: whatever suits, with Tailscale).
The tailnet holds node-a, node-c, a phone and `project-eco-sys` (tagged, offline for 29 days), so no machine online has a UDP port both ends can reach and a peer relay has nowhere to run today.
That leaves option 1: port mapping (UPnP or NAT-PMP) switched on in node-a's home router, which needs nothing else and nothing from the office.
Not during the pilot: the week measures the path it started on.
It is done when, on node-a:

- `tailscale netcheck` shows `PortMapping: UPnP` (or `NAT-PMP`) instead of nothing;
- `tailscale ping 100.110.244.74` ends `via <address>:<port>`, not `via DERP(blr)`;
- `tailscale status` shows gpu-vm `direct`, not `relay "blr"`;
- the next job's `barrier_idle.py` puts node-a within D35's 10 points of the floor.

If the router has no such setting, option 3 with `project-eco-sys` brought back online is next, if it has a public address, and then option 2.
None changes the code, and a department deployment will meet the same hard NATs on student laptops, so section 3.2 and 3.3 stand regardless.

### 3.2 The project: placement that knows the link (this project's)

Machines measure each other (the probe on 47599, reported to `POST /workers/link`; the pilot's workers read 0.5 and 0.2 MB/s), and the planner uses that for the boundaries inside a group.
Nothing measures a machine's link to the coordinator, which is the one every outer sync crosses.
The sync itself is the cheapest measurement: the orchestrator already stamps when each upload is asked for and when it lands (D35's fixed part), so bytes over that time is the machine's uplink from its first interval on, with no probe.
What the planner should do with it, by workload:

- **LoRA**: place it, and let D35's fixed part absorb the sync, as today.
- **Pre-training**: do not make a group of a machine whose sync, at its measured throughput, takes longer than the interval; say so with a problem code a person can act on (the link, and what a direct path would change).

This is small, testable on namespaces (`netns_uplink.py` already shapes a link like the relay), and is the next build in this lane after A8.

The measurement is built (2026-11-03): `GET /workers` carries each machine's `uplink_mb_s`, the median of its last five sync uploads of a megabyte or more, timed as the coordinator reads the body; the fleet card and the app's Network page show it.
The refusal for pre-training is built on `claude/uplink-placement` (2026-11-05), as designed here except for the rule, which the design got wrong:

- **Where.** The peers the planner is handed for a `pretrain` job: `plan`, `replan_group` and `try_admit_group`'s candidates. LoRA is never refused on it.
- **The rule.** A machine whose share of a sync, at its measured `uplink_mb_s`, takes longer than the other groups can cover: `2 x stage sync bytes / uplink` (up and back; the relay is near symmetric) against `sync_every x (RATE_CAP x the fastest other group's per-update time - its own group's)`. The design compared it with the interval, which is wrong twice: D35 already adds a slow group's sync to the faster groups' rates, so they train on through up to seven intervals of it at equal speeds, and the interval D35 has stretched around the slow sync always covers it. Unknown is not slow: a machine that has never synced, or a job that has not stepped, is not refused. A whole plan keeps a slow machine when nothing fits without it, and a close drops a slow machine's group only while a group without one remains: groups that are all slow send at once and hold nobody up.
- **Who says it.** Machine problems are raised by the worker (`status::raise`), and the coordinator has no path of its own for them. So the sync reply carries the coordinator's reading (`uplink_mb_s`, the sync's time, and what the others can cover), and the worker raises `uplink-slow` from it, in the catalogue's words: the rate, how long a pre-training sync of its share would take, what the others can cover, and that LoRA jobs still use it; the remedy is a direct path (3.1).
- **The test.** `netns_uplink.py` already shapes a link like the relay: a pre-training job on two machines, one shaped, is planned without it once it has synced, and the shaped one shows the problem.

### 3.3 The algorithm: a smaller sync (research)

SparseLoCo ([arXiv:2508.15706](https://arxiv.org/abs/2508.15706), read 2026-11-03) sends each replica's top-k values per chunk of 4096, at 2 bits, with an error-feedback buffer per replica.
At 512M and H=15 its sync is 17.21 MB at 3.12% density against 512.40 MB for DiLoCo, with loss 2.70 against 2.76; at 2B with 16 peers and H=50, 2.36 against 2.37 (its Tables 1 and 4).
Scaled to D21: a 1B sync near 35 MB, about 70 s over this relay instead of 35 minutes.

It is not adopted on that, for three reasons that are this project's own:

- **D34 rejected error feedback** for the state it puts on every worker. The buffer is the model's size; at 1B in fp32 it is 4 GB, on the host rather than the card, which a 16 GB laptop may or may not spare.
- **Error feedback approximates outer momentum** (the paper's own reading), and O1 measured momentum making this pool's pre-training worse. Whether the sparse form behaves like momentum here is a measurement, not an inference.
- **The download is not sparse at G groups**: the union of G sparse uploads is up to G times denser. At this pool's two to four groups that is still small.

**The experiment as planned** (O16): O1's harness, SmolLM2-360M from scratch on FineWeb-Edu, two groups, `sync_every 50`: int8 (D34) against top-k at 3.12% and 2 bits with error feedback, held-out loss against O1's noise floor (0.0186), bytes per sync from the orchestrator's account, on namespaces with node-a's side shaped like the relay. About three hours of node-a's card in a claimed night.

**Measured 2026-12-09** (`scripts/ops/o16_sloco.py`, results in [`o16-results.json`](o16-results.json)).
Not the 360M harness above but O1's own (SmolLM2-135M from random init, FineWeb-Edu, two groups, 500 steps, a sync every 50, `mu = 0`, moments kept), so the control is O1's regime and its noise floor (0.0186) applies; two machines in namespaces on node-a's card, unshaped, a fresh pool per run, no run excused a group or restarted.
SparseLoCo was simulated in the trainer (`DSCP_SIM_SPARSELOCO`): each group's change since the last sync, with error feedback, compressed as SparseLoCo compresses it and uploaded as the base weights minus that, so the coordinator's mean is SparseLoCo's outer step at momentum 0 and outer learning rate 1; the bytes are what its own wire would carry (2-bit values, 12-bit positions, two 16-bit magnitudes per 4,096). The paper does not give its 2-bit quantiser; this one keeps a value's sign and one of two magnitudes per chunk. The first sync goes whole.

| Arm | Density | Error decay | Held-out (two groups) | Against int8 | Bytes a sync |
|---|---|---|---|---|---|
| int8 (D34), two runs | | | 6.4366, 6.4244; 6.4382, 6.4387 | | about 143 MB |
| SparseLoCo, two runs | 3.12% | 0.95 | 6.6149, 6.6072; 6.6277, 6.6163 | +0.182 | 7.5 MB |
| SparseLoCo | 6.25% | 0.95 | 6.5576, 6.5340 | +0.111 | 14.9 MB |
| SparseLoCo | 12.5% | 0.95 | 6.5662, 6.5328 | +0.115 | 29.6 MB |
| SparseLoCo | 25% | 0.95 | 6.4628, 6.4742 | +0.034 | 59.1 MB |
| every value at 2 bits | 100% | 0.95 | 6.5283, 6.5154 | +0.087 | |
| SparseLoCo | 12.5% | 1.0 | 6.4913, 6.4783 | +0.050 | 29.6 MB |
| SparseLoCo | 3.12% | 1.0 | 6.6155, 6.5998 | +0.173 | 7.5 MB |
| SparseLoCo | 6.25% | 1.0 | 6.5506, 6.5260 | +0.104 | 14.9 MB |
| SparseLoCo | 25% | 1.0 | 6.4610, 6.4572 | +0.025 | 59.1 MB |
| every value at 2 bits | 100% | 1.0 | 6.6020, 6.6110 | +0.172 | |
| int8, 2,000 steps | | | 5.6675, 5.6758 | | about 143 MB |
| SparseLoCo, 2,000 steps | 25% | 1.0 | 5.7015, 5.7029 | +0.031 | 59.1 MB |

The two runs of each repeated arm agree to 0.014, inside the noise floor; the other rows are one run each, and those from the 100% row at decay 0.95 on shared the card with an idle server (recorded in the results).

**Read.** At this pool's regime SparseLoCo is not free, and no setting tried stays inside the noise floor. The best is 25% with no decay: +0.025 at 500 steps and +0.031 at 2,000, for a sync 2.4 times smaller than int8's. The gap does not close on a run four times as long.

- **Below 25% the held-back change is the cost.** At 3.12% the decay hardly matters (+0.182 at 0.95, +0.173 at 1.0): each interval sends a thirtieth of what a group moved, and the rest waits in the buffer while the groups restart from weights that lack it.
- **The decay and the quantiser trade against each other.** At 12.5% and 25%, decay 1.0 is better (+0.050 against +0.115, +0.025 against +0.034). With every value sent at 2 bits it is worse (+0.172 against +0.087): with no decay the rounding error of a two-magnitude quantiser keeps growing in the buffer. Top-k keeps the values of more even size, which two magnitudes fit, so 25% beats 100%.

What this does not say: whether it holds with the paper's own quantiser (not published), at its H=15, or over its thousands of outer steps; these runs have 9 and 39.
On the bytes: 25% is 59 MB a sync against int8's 143 MB, so over the relay (0.5 MB/s) a 135M sync is about 2 minutes each way instead of about 5, and a 1B sync about 15 minutes instead of 35, for about 0.03 of held-out loss.
**Decision for now: int8 stays the sync (D34).** A machine behind the relay is handled by placement (3.2), and a direct path (3.1) removes the cost outright. 25% with no decay is the setting to start from if a pool's relayed machines ever outnumber its direct ones; the error buffer is then four bytes a parameter on each host.

## 4. Order

1. A8, measured tonight (2026-11-03) on `netns_uplink.py`; merged only if node-a's wait beyond the floor falls by more than two runs of one binary differ.
2. The owner's choice of 3.1 after the pilot, which turns the rest from necessary into insurance on this pool.
3. 3.2, placement by measured uplink, because a department's laptops will be behind hard NATs whatever this pool does.
4. 3.3's experiment, only after 3.2, because it is the expensive one and only pre-training needs it.
