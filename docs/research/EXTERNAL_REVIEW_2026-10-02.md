# Adjudicating two outside blueprints: the intranet swarm, and the native stack

A second agent (Antigravity) was given the owner's direction of 2026-10-02 and produced two documents:
"Comprehensive Architectural Blueprint: The Zero-Setup Intranet GPU Swarm", and
"Low-Level Binary Systems, Native CUDA Optimization, and Wire Streaming Architecture".
The owner asked for both to be analysed and verified, and added a direction of their own: low-level code wherever it removes overhead, custom CUDA if it is needed, transfers that stream, are hashed and survive faults, and a program that identifies the machine and does the rest by itself.

Written 2026-10-02.
Status: **adjudication**.
It changes `design/ZERO_SETUP.md` (section 4.16 and the build order) and is the reasoning behind D38.
`DECISIONS.md` remains the authority.

The method is the one `EXTERNAL_REVIEW_2026-09-07.md` used: each claim is checked against a measurement in this repository, a decision, or the code, and gets one of four verdicts.

---

## The headline

**The direction is right and mostly already decided; the numbers are not measurements.**

Both documents describe D36 and D37 back to us: one binary, no container, an OpenAI-compatible endpoint with batched decoding, one folder tree, a switch for the big models, a sealed network.
That is agreement, and it is worth having from a reader who started cold.

What they add that is new falls in three piles.

- **Worth taking**: every large transfer streamed, resumable and verified; a per-job account of where the time goes; the hardware identified by the program and matched to a build.
  Most of this exists, and the gaps are named below.
- **Stated as measured, and not measured by anybody**: a fused CUDA kernel at "12-28 us, up to 100x faster", "8 to 10 tokens per second on a 70B", a table of compute time for 1 to 32 concurrent users, "double-click, running in 10 seconds".
  No such kernel exists, nothing above 14B has been held by this pool, and no batched decoder has been written.
  These are estimates, some plausible, and they are treated as estimates.
- **Contradicted by what was measured or decided here**: a Wi-Fi boundary "caps generation at about 15 tokens/s" (it ran at 42-44), an install of 80-120 MB (the CUDA libraries alone are 3.6 GB), Raft-lite over a mirrored WAL (D37 rejected it, with reasons), a kernel launched from the Rust supervisor through `libcuda` (it cannot reach the trainer's tensors).

## Verdicts in one table

| Claim | Verdict | Why |
|---|---|---|
| Native binary, not a container | **already decided** | D36, D37, `ZERO_SETUP.md` 4.14 |
| OpenAI-compatible endpoint, SSE, continuous batching, a chat page | **already decided** | D37, 4.9, Sprint Q; not built |
| Each stage keeps its own half of the KV cache | **already decided** | 4.9; it is what a pipeline split does |
| A switch for 30B to 70B | **already decided, unmeasured** | D37; O11 is still open |
| Model downloads chunked, hashed, resumable | **already built, differently** | per file, SHA-256, `Range` resume, a LAN mirror (`daemon/models/fetch.py`, `daemon/api/mirror.py`) |
| The same for datasets | **adopted and built today** | the shared corpus: streamed, resumed by range, digest before rename |
| The same for the runtime's wheels | **adopt** | Sprint N already plans the mirror; resume and digest are stated in 4.16 |
| The build matched to the card's compute capability | **already built** | `cu126` or `cu129` by `compute_cap` and driver (`worker/src/main.rs`) |
| No CUDA toolkit needed | **already true** | PyTorch's wheels carry the CUDA runtime; only the driver is the host's |
| A per-job account of compute, codec, wire and waiting | **adopt** | it is the gate D38 needs, and only parts of it are reported today |
| Custom CUDA kernels | **adopt, behind a measurement** | D38; inside the trainer through NVRTC, never from the supervisor |
| A fused int8 kernel is the first optimisation | **reject as first** | the codec is under 2% of a step; see below |
| Driver API from Rust (`dlopen libcuda`, `cuLaunchKernel`) | **reject** | a second process is a second CUDA context |
| `splice`, RIO, kernel bypass, pinned ring buffers | **reject, as D30 did** | the hop is under 1% of a token |
| BLAKE3, 4 MB content-addressed chunks, a Merkle root | **reject the mechanism, keep the property** | SHA-256 hashes at 2.1 GB/s here; there is nothing to deduplicate |
| phi-accrual failure detection | **defer** | fixed timeouts pass the rehearsal; revisit on a false eviction |
| Raft-lite, anchors only, WAL mirrored every 10 s, 15 s failover | **reject** | D37; and the owner asked that everyone connected votes; an election starts after 90 s, the barrier's bound |
| Failover "without loss of progress" in 2 s | **reject as a claim** | a job rejoins at the next outer close, which is what is promised |
| "Air-gapped", no data leaves the network | **not true yet** | models and wheels come from the Hub; no TLS (`SECURITY.md`) |
| 80-120 MB, running in 10 seconds | **reject as a claim** | first run downloads gigabytes; the mirror makes it LAN speed |
| The tree with `bin/`, `config/`, `shards/` | **reject** | the tree is built (`worker/src/storage.rs`); nothing moves |
| ChaCha20-Poly1305 on frames, pinned TLS | **already decided** | 4.15, Sprint T |

---

## What was checked, and against what

### The network figures are ours, and two of them were carried too far

The 0.11 ms, 5.62 ms and 64.9 ms figures are from `reference/CABLE_TEST.md` (2026-09-24), and they are quoted correctly in one document and loosely in the other.
0.11 ms is a 64-byte round trip on the cable; a 4 KB hop, which is what a token sends, is 0.36 ms.
5.62 ms and 64.9 ms are the median and 99th percentile of that hop on Wi-Fi.
The Wi-Fi 5 column (14.2 ms, 142 ms) was not measured by anyone here.
"118 MB/s" is what a gigabit link should carry and what the shaped harness carries; the one real cable test moved 58 MB/s, and why it was half is still unexplained.

The conclusion drawn from them is wrong in one place.
"On Wi-Fi a 15 ms hop caps generation at about 15 tokens/s" is contradicted by the run on 2026-09-29: Qwen2.5-7B at nf4, split across node-c and node-a over Wi-Fi, 42-44 tokens/s.
One boundary at a 5.6 ms median costs a quarter of a 22 ms token, not all of it.
What Wi-Fi costs inference is the tail and the prompt (`ZERO_SETUP.md` 4.9), and more boundaries multiply both.

### The 70B arithmetic is an upper bound, and the memory table has no room in it

"8 to 10 tokens per second on a 70B" divides 39 GB of weights by a card's memory bandwidth.
That is the ceiling for a decoder that is bound by memory bandwidth and nothing else.
bitsandbytes nf4, which is what this pool loads, dequantises on every forward and is bound by that; and the published two-node figures for a 70B at Q4 are 2.8 tokens/s on gigabit and 6.1 on 2.5 GbE (4.9).
The honest statement is the one 4.9 already makes: unmeasured, and a question of how many cards are on the switch.

The table that fits a 70B (43-45 GB) on five cards totalling 44 GB cannot work.
Every card also holds a CUDA context (0.3-0.5 GB), its share of the KV cache for every conversation, and whatever the desktop is drawing; the planner sizes a stage against free memory with headroom (`daemon/scheduler/topology.py`), not against the label on the card.
A 70B needs roughly 55-60 GB of pooled memory before the first conversation, which is seven or eight laptops, not five.
The same applies to 32B on 24 GB.

### The fused kernel: the figure is invented, and the saving is small where it is real

The "Python PyTorch int8 block codec: 300-3,400 us" is D32's own measurement.
The "native fused CUDA kernel: 12-28 us" beside it is presented as measured and was not; the kernel in the document has never been compiled, and as written it would not behave as described (one thread per block of 32 reads its values one at a time, and the scale is stored in bf16 where the wire's layout is the tensor's own dtype).

Suppose it were true.
The timed two-machine run that made int8 the default took 0.715 s a step (`reference/INCIDENTS.md`, 2026-09-29), and a boundary runs the codec four times a step: an encode and a decode forward, and the same back.
At the top of D32's range (3.4 ms to encode, 1.1 ms to decode) that is 9 ms of 715: **1.3%**.
For decoding, D30 measured the whole hop, codec and thread handoffs included, at 190-200 us of a 22 ms token: **under 1%**.
A kernel that removed the codec entirely would not be visible in a job.

Where the time is, by the same measurements: about 11 ms per stage per token in eager HuggingFace decoding at batch 1 (D30), and the dequantise-and-multiply of nf4 at 30B and above.
Those are the candidates, in that order, and the first is fixed by batching and a static cache before any hand-written kernel (Sprint Q).

### Where a custom kernel can live, and where it cannot

The owner's direction is that custom CUDA is written if it is needed, and D38 records that.
The route the document proposes is the one that does not work: the Rust supervisor loading `libcuda.so.1` and calling `cuLaunchKernel`.
The supervisor is another process, so it would hold another CUDA context; the trainer's tensors are not visible from it, and getting them there is a copy through host memory, which is the overhead the kernel was meant to remove.
Two contexts on a 6 GB card also cost twice the context memory.

The route that does work needs nothing new installed.
The runtime already carries NVRTC (`nvidia/cuda_nvrtc/lib/libnvrtc.so.12`, checked on node-a), so a kernel can be compiled for the card it is on, at first use, inside the trainer's process and context, and launched on torch's own tensors.
That gives the document's "compiled for the detected architecture" without a fatbin per architecture, a wheel per platform, or a compiler on a student's laptop.

### Hashing: the property is right, the mechanism is not needed

"Chunk every large file into 4 MB pieces named by BLAKE3, with a Merkle root" is asked for so that a transfer resumes and is verified.
Both properties are met per file today for models (a `.part` continued by `Range`, the Hub's published SHA-256 checked before the rename) and, from today, for built corpora.

- **Speed.** SHA-256 on node-a runs at 2,083 MB/s on one core (the CPU has SHA-NI), seventeen times a gigabit link and far past any Wi-Fi.
  BLAKE3 would matter on 10 GbE, which no laptop here has.
  It would also be a new dependency on both sides: Python's `hashlib` has no BLAKE3.
- **Deduplication.** Fixed 4 MB chunks deduplicate only when two files share aligned content.
  Two base models share none, and an adapter is its own small file beside the base; there is nothing to save.
- **Damage.** TCP and the frame CRC already make silent corruption rare; what happens on Wi-Fi is that a transfer stops.
  Resuming from the last byte received answers that, and a whole-file digest answers the rest.

Per-chunk digests earn their place for one thing later: fetching only the leased spans of a corpus (D25), where a machine never holds the whole file and so cannot check a whole-file digest.
That is noted in 4.13 as part of that work.

### Succession: the document describes what D37 rejected

"Raft-lite": only Tier 1 machines vote, the WAL is mirrored every 10 seconds, a standby takes over after 15 seconds, and workers reconnect within 2 with no loss of progress.
D37 was decided the same day and differs on each point, on purpose.

- **Who votes.** The owner's words were that everyone connected votes; D37's election is a majority of the last known roster, with eligibility to *be* coordinator narrower than the right to vote.
- **What is replicated.** A snapshot per state change, not a WAL stream: Litestream has no failover, LiteFS needs FUSE and a lease service, and the database is megabytes that change at outer closes.
- **What is promised.** A job rejoins at the next outer close.
  "Without loss of progress" would need the inner steps since the last close to survive, and they live on the workers, which is why they do.
  The 15 s and 2 s figures are design targets nobody has run.

### Storage: built, and not the tree that is drawn

The document's tree has `bin/`, `config/`, `shards/` and a database under `data/`; the tree in 4.13 is the one the worker already used, defined once in `worker/src/storage.rs`, and D37 says nothing moves.
Its three rules are in 4.13 already: a root a person chooses, two caps evicted least recently used, and a machine holding only the shards its layers are in.
"Machine A never downloads layers assigned to other machines" is true for a model whose shards align with the split and false otherwise: a safetensors shard is fetched whole.

### Security: three claims to correct before anyone repeats them

- **"Complete air-gapped mode."** A worker fetches models from the Hub and wheels from PyPI unless the coordinator's mirror has them.
  A pool can be run closed once the mirror is seeded; it is not closed by default.
- **"Unauthenticated devices cannot snoop on activations."** They cannot join or call the API.
  They can read the wire: there is no TLS and the data plane is in the clear after the handshake (`SECURITY.md`, *What is not*).
  Sprint T is what makes the sentence true.
- **"Strictly typed binary frames, no code over the wire."** True: tensors are never unpickled, and a worker runs the trainer its signed binary carries.

### Installation: the size and the ten seconds

The supervisor is a few megabytes and the desktop package tens.
A machine that trains also needs Python, PyTorch and the CUDA libraries; `site-packages/nvidia` alone is 3.6 GB on node-a, and `provision` asks for 12 GB free.
So the first run of a contributing machine is a download measured in minutes on a campus link, which is why 4.4 has the coordinator mirror the wheels: the room pulls them once.
A machine that only coordinates or only asks questions needs none of it, and that is the ten-second case.

---

## A third document, the same evening

A third blueprint arrived after D38 was recorded, and cites it.
It takes over most of the corrections above: kernels inside the trainer by NVRTC, the 5% gate, batched decoding before any kernel, SHA-256 per file, resume by range, write beside and rename.
Its conclusion about the wire, that a hop stays a few percent of a token with many users, agrees with what was measured.
What it still gets wrong is below, because its figures are written as measurements and most are not.

| Claim | Verdict | Why |
|---|---|---|
| Opening diagram: the Rust binary loads `libcuda`, calls `cuLaunchKernel`, shares pinned memory with the trainer | contradicts its own section 1.2 and D38 | a second process is a second CUDA context |
| Dispatch costs 20 to 35 us per tensor | not measured here | no time account exists yet; this is what the account is for |
| Precompiled fatbins per architecture, NVRTC only for a new card | rejected in D38 | one path, NVRTC on the machine, is less to ship and to test |
| Cable carries 118 MB/s | not what was measured | 58 MB/s through the real path on node-a to node-c; 118 is the line rate |
| Wi-Fi hop of 15 ms caps generation near 15 tokens/s | contradicted | 5.62 ms measured (its own table says so), and 42 to 44 tokens/s on a 7B split over Wi-Fi |
| The Wi-Fi 5 column | not measured | no Wi-Fi 5 link has been tested |
| Frame carries a 16-bit length and a JSON manifest | wrong | kind 4 has a binary table: a `<H` count and `<BBB` entries with shapes as `Q` (`daemon/net/wire.py`) |
| CRC-32 by the SSE4.2 instruction, under 5 us per MB | wrong twice | that instruction computes CRC-32C, a different polynomial from the zlib CRC-32 the frame uses; and zlib measures 2.8 GB/s here, about 350 us per MB |
| Pinned write-combined ring buffers, `recv_into` pinned memory, two CUDA streams | not built, not planned | D30 measured the data plane and kept it; D38 reopens it only if the account shows over 5% |
| Compute time per token for 1 to 32 users on a 32B | invented | nothing above 14B has run, and batched decoding does not exist yet |
| A 5.44 KB boundary crosses the cable in 0.046 ms | arithmetic without the hop | a 4 KB hop measured 0.36 ms; the floor is the round trip, not the bytes |
| Sync shards and adapters resume by range with a digest | not yet | streamed from the file since today; retried whole, no digest (4.16's table) |
| A dropped stage ends the stream with an SSE `error` and requests reroute | design | Sprint Q; there is no endpoint yet |
| `models/` holds 4 MB content-addressed chunks; Sprint N gets BLAKE3 | rejected in D38, and contradicts its own section 4.1 | |
| Sprint Q wires fused int8 kernels into the boundary | contradicts its own section 1.3 | the codec is 1.3% of a step |
| ChaCha20-Poly1305 on kind 4 frames | undecided | 4.15 says an AEAD, chosen by measuring it against gigabit |
| Sprint U replicates the SQLite WAL | not D37 | a snapshot per state change |
| Windows `.exe`, macOS `.dmg`, `.rpm`, firewall rules for 47599 to 47620 | none exists | Nvidia on Linux first; the ports in use are 47600, 47610 and 47615 |

Three things in it are right and worth keeping in view.
The KV cache never crosses the wire: each stage keeps the cache for its own layers, and only the boundary tensor moves, which is how Sprint Q is designed.
The payload arithmetic holds: Qwen2.5-32B has a hidden size of 5,120, so one token's boundary is 10.24 KB in bf16 and 5.44 KB in int8 with its scales.
And its formula for a token's latency is the right shape, once the hop term is the measured hop and not bytes over line rate.

The same evening `worker/trainer.py` gained write beside and rename for adapters, weights, optimiser state, RNG state and recoded shards, and the worker sends adapters and sync shards from the open file (commit `725cd6e`).
It was checked here afterwards: a rename leaves the old bytes with a sender that has the file open, the body's length is taken when the file is opened, and a retry opens it again.
One gap was closed: a trainer killed between the write and the rename left a full-size file behind for good, so the rename is now one helper that removes its file on any error, and a trainer sweeps its own job and stage's leftovers when it starts.
The unit suites pass; **no job has run on a GPU with it**, and the outer-sync path is not accepted until one has.

### Its revision

A revision of the third document followed, with the table above applied.
Corrected in it: the opening diagram (the supervisor spawns the trainer, which owns the one CUDA context), the network table (58 MB/s on the real path, 42 to 44 tokens/s over Wi-Fi), the frame layout and the CRC, and the roadmap (no BLAKE3, no kernel in Sprint Q, an AEAD chosen by benchmark, a snapshot and not a WAL).
Its statement that the receiver reads with `recv_into` and tensors are views of that buffer is true of `daemon/net/wire.py`; the buffer is ordinary memory, not pinned.

Still wrong, and unchanged from the version before:

| Claim | Verdict | Why |
|---|---|---|
| Section 1.2: boundary operations "must be executed" by fused kernels, with the int8 kernel listed | contradicts its own 1.3 | the codec is 1.3% of a step, under the gate |
| Dispatch costs 20 to 35 us per tensor | not measured here | |
| Precompiled fatbins per architecture | rejected in D38 | |
| Cable above 45 tokens/s | labelled an estimate, and is one | no cabled generation run has been timed end to end |
| A 4,000 token prompt crosses a cable in 0.4 s | line rate again | 41 MB at the measured 58 MB/s is 0.7 s |
| Section 2.3: pinned ring buffers and two CUDA streams | not built, not planned | D30, unless the account reopens it |
| Section 3.2: the table for 1 to 32 users | invented compute times, and 118 MB/s with no hop | its conclusion survives, its numbers do not |
| Section 4.1: sync shards and adapters resume by range | not yet | 4.16's table |
| Section 5.2: 4 MB chunks under `models/`, Windows and macOS installers, ports 47599 to 47620 | as before | |
| Section 7: a hop is 0.11 ms plus bytes over 118 MB/s, 0.29 ms for four users | below what one user measured | a 4 KB hop is 0.36 ms |
| Sprint U: a majority of the connected roster | not D37, and the difference is the point | D37 counts the last known roster; a majority of whoever is connected lets each side of a split elect its own coordinator |

### The same text again, 2026-10-03, with a report of the dry run

The revision came back unchanged, so the table above stands as it is.
With it came the other tool's report of job `e7ee6b883b2e`, and that report agrees with the record in `reference/INCIDENTS.md`: 1,000 steps on two groups, 49 outer steps, no restart, no missed sync, both adapters delivered.
Two things in it are that tool's own and were not re-run here: a rate of 3.61 for node-c's group, and a count of 2,283 torch tests.
Its list of what is ready names the same next steps as `RESUME.md`'s plan, and offers to cut 0.11.0 on a phrase; a release still waits for the owner's own words.

### A fourth text, 2026-10-03: tensor parallelism against pipeline parallelism

A report on Zach Mueller's note of that name, with a proposal to add tensor parallelism inside a machine, interleaved 1F1B and speculative decoding.
It has its own document, [`TENSOR_VS_PIPELINE.md`](TENSOR_VS_PIPELINE.md), because the question deserved research and not only a check.
In short: its conclusion about machines is this project's own (D5, D19) and is now supported by other people's measurements; its cable figure is three times too low (0.11 ms is a 64-byte round trip); its training bytes mix two shapes; interleaving does add traffic, by its own source; its draft model has the wrong vocabulary; and D38 is not a criterion for tensor parallelism.
Adopted from it: speculative decoding as Q6, gated by Q1.

With it came word that the third document had been revised again.
The lines named were read: Sprint U now says a majority of the last known roster, the hop is 0.36 ms plus bytes over 58 MB/s, models are whole safetensors files under `models/<basename>/`, and the ports are the three in use.
Those rows of the table above are closed; the rest of that file was not read again.

---

## What changes

1. **D38** records the owner's direction and the gate: native code where a measured job says it pays, inside the trainer; every large transfer streamed, resumable and verified; the machine identified by the program.
2. **`ZERO_SETUP.md` 4.16** states the three as design, with what exists and what is missing.
3. **Built today**: built corpora are shared through the coordinator, streamed both ways, resumed by range, verified before a trainer sees them.
4. **Sprint Q gains a first step**: the time account for a decoded token, per stage, before and after batching, so that the next optimisation is chosen by it.
5. **Nothing in D30, D36 or D37 is reversed.**
6. **2026-10-03**: D5 gains a note on tensor parallelism, the plan gains Q6 and O15, from the fourth text (`TENSOR_VS_PIPELINE.md`).
