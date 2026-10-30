# Peer outer sync inside a wired island

**Built 2026-09-30** (`worker/src/peer.rs`, `daemon/scheduler/peer_sync.py`, `sync_path: "auto"`). Wire transport on TCP port 47620 using ChaCha20-Poly1305 and ring reduce-scatter/all-gather.
(Note: D36 was assigned to Zero Setup; peer sync operates under `sync_path: "auto"` with int8 quantisation per D34).

## Why

Every group's outer-sync traffic goes through the orchestrator's one network port: each group uploads its whole stage and downloads the average, `2 x G x shard` bytes through one link per outer step.
On Wi-Fi that is the right shape, because every link shares the same air and a peer exchange would move the same bytes through the same channel.
On a switch every machine has its own full-duplex port, and the orchestrator's port becomes the limit however many ports the switch has ([`../research/WIRED_LINKS.md`](../research/WIRED_LINKS.md) §5, §10.3).

**Measured in software, 2026-09-30** (`scripts/ops/netns_switch.py`): one namespace per machine on a bridge, every port shaped to 1 Gb/s both ways (119 MB/s measured), the real orchestrator, and G groups uploading a real-sized 362M shard at once and fetching the average.
Against it, the same machines exchanging what a reduce-scatter and an all-gather move, with no arithmetic.

| groups | hub, bf16 shard (705 MB) | peer exchange, bf16 | hub, int8 shard (374 MB) | peer exchange, int8 |
|---|---|---|---|---|
| 2 | 51.0 s, 2.82 GB through the hub port | 5.9 s, 1.41 GB per port | 21.2 s, 1.50 GB | 3.2 s, 0.75 GB |
| 3 | 94.2 s, 4.24 GB | 7.9 s, 1.88 GB | 31.8 s, 2.25 GB | 4.3 s, 1.00 GB |
| 4 | 106.7 s, 5.65 GB | 8.9 s, 2.12 GB | 49.7 s, 3.00 GB | 4.8 s, 1.13 GB |

The hub port carried exactly `2 x G x shard`, and its window grew with G; a peer port carried `2 x shard x (G-1)/G` and its window barely moved.
Bytes alone would have been 24-47 s through the hub at bf16; the rest of the hub's window is the orchestrator's averaging and slice writing, on one CPU and one disk, which a peer sync splits G ways.
The peer column has no arithmetic in it; an owner's share of the averaging comes on top, and is about `1/G` of what the hub column spends on it.
Evidence: `../research/switch-bench-2026-09-30.json`.
A 1.7B model is 4.7 times these bytes.

## What stays where it is

- **The barrier stays on the orchestrator.** Arrivals, the deadline, dropped and excused groups, re-seeds, leases and D35's rates are all decided there, from arrival times, exactly as now. They are the hardest-won code in the project and none of them needs the bytes.
- **The orchestrator keeps the record.** Resume, a replacement machine, the final artefact, checkpoints and D33's late merges all read the global weights, so the orchestrator still holds them after every step. It receives them once (`1 x shard` per stage), off the critical path, instead of `2 x G x shard` on it.
- **Rust owns the network (D4).** The supervisor moves the bytes; the arithmetic is Python, and the same function.

## One outer step, peer path

1. The trainer writes its sync file and emits `sync`, unchanged.
2. The supervisor posts a **manifest** instead of the file: its size and the tensor names and byte counts. The orchestrator records the arrival as it records an upload today, so the barrier closes on the same rule.
3. At the close the orchestrator answers every member's poll with a **plan** instead of weights: the members in a fixed order, each one's address on the island, and which tensor names each owns, split by bytes so every owner carries about `shard/G`. The served metadata (outer step, rate, re-seed, lease) comes with it.
4. **Reduce-scatter.** Each member sends every owner that owner's tensors from its own file, and receives its own tensors from every other member.
5. **Owners average.** Each runs `diloco.apply_to` over its own names, with the members' parts in plan order. At `mu = 0` the result is the plain mean, which is what the orchestrator computes too (below), so it is the same bytes.
6. **All-gather.** Each owner sends its averaged tensors to every other member, encoded as the job's `sync_codec` says. Each member assembles the stage's global weights and writes the trainer's `want` file by rename, as now.
7. **The record.** Each owner uploads its averaged tensors to the orchestrator in the background, while training has already resumed. The orchestrator stitches them into the step's global weights file, which is what every other reader uses.

Per port, steps 4 and 6 move `2 x shard x (G-1)/G`, split across both directions of a full-duplex port.

## The orchestrator's endpoints

All under `/api/v1/jobs/{id}/sync/{outer_step}/`, bound to the member's `node_id` like the upload (`daemon/api/orchestrator.py`):

| request | answers |
|---|---|
| `POST manifest` `{"tensors": {name: bytes}}` | `{"path": "peer"}`, or `{"path": "hub", "reason": ...}` and the member uploads as always |
| `GET plan` | 202 while members are still arriving; then this member's view (its stage's replicas in group order, how to dial each from here on port 47620, and every member's tensors), or `hub` |
| `POST share` (the owner's averaged tensors) | `closed: false` until the last share, which stitches and commits the step |
| `GET served` | 202 while open; the step and what `download_sync`'s headers would have said (rate, re-seed, lease); or `hub`, and then the member uploads |
| `POST fallback` `{"reason": ...}` | marks the step `hub` for every member |

The state is in memory only (`Job.peer_steps`), so an orchestrator restart answers `hub` to everyone, and the hub path is the one that survives restarts.
A peer close reports drift 0: drift needs the previous global weights, which no owner holds.

## When it is used, and when not

The orchestrator chooses per step, at the close, and chooses the hub unless all of these hold:

- every member of the stage is in one **wired island** (D28: measured links of 60 MB/s or more between them);
- **every group arrived**: nobody dropped, excused or late this step;
- **no late merge is pending** (D33 folds a late group against the global weights it started from, which only the orchestrator has);
- the outer momentum is 0 (O1; a momentum buffer would need an owner that never changes);
- the previous step's record is complete;
- every stage's replicas hold the same tensors (the groups split the model at the same layers), since owners average name by name;
- the job asked for it with `sync_path: "auto"`. The default is `hub` until the acceptance below passes on hardware, as int8 was.

A Wi-Fi pool, a mixed pool and every existing test therefore take the hub path, unchanged.

**Any failure turns that step back into a hub step.** A member whose exchange fails (a peer that does not answer, a short read, a CRC error) tells the orchestrator, which marks the step `hub`. Every member's next poll then says "upload", and each uploads the file it still holds. The step closes on the ordinary barrier with its ordinary deadline, and a member that died is dropped by it as today. Nothing waits on a peer longer than the peer timeout, and one member's failure reaches the others quickly: while it waits, each member asks the orchestrator every two seconds whether the step went to the hub, and stops dialling a peer that has not answered in 60 s.
A group that never sends its manifest costs one barrier deadline, not two: the manifests count as arrivals, so after the fallback the hub barrier's deadline has already been running since the first of them.

## Why the average is the same bytes

`_advance` computes `t - (0.7 pi + 0.3 pi)` with `pi = t - local`, in float64, stored to float32.
At `mu = 0` that is `local` up to float64 rounding, and measured on 84M values at four drift scales it was `local` to the bit every time.
So an owner that computes the mean of the members' parts, in plan order, with `_accumulate` and `_mean`, writes what the orchestrator would have written, without the previous global weights, which under int8 no member holds exactly.
The build makes that explicit: at `mu = 0` both paths take the mean directly, and a test checks the shortcut against `_advance` on random data.

## What it costs

- **A listener per worker for the exchange.** The data plane's frame (`!QBI`, D30) carries tensors already; the exchange has its own small framing (a hello with the step's token and a sha256, then the file) on port 47620, the top of the range the firewall instructions already open, so a pipeline boundary and a sync never share a connection.
- **The owner's arithmetic on the worker's CPU.** `1/G` of the stage per owner, in numpy, from the embedded `daemon/` (`worker/build.rs`); D29 measured the whole 362M model at 9.2 s for two groups on one CPU, so a share is seconds.
- **Disk on each worker:** its own file, `G-1` parts of its share, and the assembled result. About `3 x shard` at the peak, against `1 x` today.

## Run end to end, in software (2026-09-30)

`scripts/ops/netns_switch.py --train`: three real workers and their trainers on node-a's RTX 3060, each in its own namespace on the shaped gigabit switch, the real orchestrator on a fourth.
Three groups of SmolLM2-135M cut to 8 layers (three whole models have to share a 6 GB card), 40 steps, a sync every 10, int8 syncs (60 MB shards), the same job with `sync_path` `hub` and then `auto`, release build.

| | hub | peer |
|---|---|---|
| outer steps | 3, all through the hub | 3: the first through the hub (it seeds), then 2 among peers on all three workers |
| wait at the barrier, per worker, whole run | 22.3-23.8 s | 16.8-19.0 s |
| steps 1 and 2, worker g0 | 7.3 s, 10.5 s | 4.8 s, 6.8 s |
| wall clock | 51.6 s | 45.9 s |

One peer step, on g0: plan 0.5 s after the manifest, parts cut 0.1 s, sent 0.4 s, received 0.2 s, share averaged 1.4 s, sent and recorded 1.6 s, stitched 0.4 s.
This is the smallest shard the bench measured against, where the hub's disadvantage is least; at 362M the bench put the hub's step at 21-50 s against 3-5 s of peer bytes.
Evidence: `../research/peer-sync-acceptance-2026-09-30.json`.

It also found two defects outside the peer path, both fixed (`../reference/INCIDENTS.md`): the hub never served a single-stage group its final norm, and colliding link probes made the switch look like Wi-Fi.

**The drill** (`--drill`): the same job, with the last worker's cable pulled right after the first peer step.
Step 2 waited one barrier deadline for the missing manifest, fell back to the hub, and closed over both survivors 4 s later; the lost group was excused 10 minutes on and the job finished `done`.
Getting there found three defects, fixed (`../reference/INCIDENTS.md`, *A group that left at a sync boundary was never let go*), one of them in every job: a machine that vanished at a sync boundary was never condemned.

**Not yet shown:** three separate machines on a real switch; a model large enough for the bytes to dominate.

## Build order, each landing on its own

1. **The shortcut and a share of the step** (Python): `apply_to` over a subset of names, and stitching shares into one file. Unit tests: shares stitched equal the whole step, byte for byte.
2. **The orchestrator's half:** the manifest arrival, the plan, the `hub` fallback mark, the record upload and stitching, and the eligibility rule. Integration tests with scripted workers, including a member that fails mid-exchange.
3. **The supervisor's half:** the exchange listener and client, running the share, assembling `want`. Rust unit tests over loopback.
4. **Acceptance on `netns_switch.py` with real workers:** three groups of a 135M pre-train on node-a's GPU, peer and hub arms from the same seed, identical global weights at every step, and the outer-step window measured on the shaped switch. Then one member killed mid-exchange: that step goes to the hub and the run carries on.
5. **On hardware** when a switch and three machines exist (O11's step 3).

## What it does not do

- **Nothing on Wi-Fi**, by construction.
- **Nothing across islands.** Two rooms on their own switches, joined by the campus network, still sync through the orchestrator; a hierarchical version (average inside each island, then between islands) is the next step if that shape appears.
- **Nothing for the pilot's LoRA job.** A LoRA adapter is megabytes; the hub carries it in seconds. This is for D21's pre-training at 1-2B on a switch.
