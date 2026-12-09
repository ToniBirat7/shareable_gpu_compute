# The owner's open decisions, each with a recommendation (2026-12-08)

Written after a three-week pause, to unblock the backlog.
Every open BACKLOG row is either the module split (W25), work that needs node-b or the Mac, or one of the decisions below.
Each one names the evidence, the options, a recommendation with its cost, and how it would be accepted.
A "yes" to a recommendation becomes a sentence in [`../DECISIONS.md`](../DECISIONS.md) and a row fixed in [`../BACKLOG.md`](../BACKLOG.md).
Nothing here is decided until the owner says so.

**2026-12-08: the owner approved sections 2 to 5 as recommended (D119, D100/D111, D101/D103, D114), recorded as D43 in `../DECISIONS.md`.** All four are built, each with its end-to-end check (`../RESUME.md`).
**2026-12-09: section 8 is closed.** 0.12.12 and then 0.12.13 were published on the owner's go-ahead; 0.12.11 stays unpublished.
Sections 6 and 7 are still open. Antigravity's audit of 2026-12-09 recommends a yes to every row of both; that is its view, recorded in `../RESUME.md`, not a decision.

## 1. Ordered by what each would unblock

| # | Rows | Question | Recommendation | Cost |
|---|---|---|---|---|
| 1 | D119 | What an ended job's files are kept for | Keep only what each state can still use, and say which files are reclaimable | about 1 day |
| 2 | D100, D111 | Split a pipeline by speed as well as memory | Yes: by measured seconds per layer, capped by memory | 2 to 3 days |
| 3 | D101, D103 | Dial a cable before any measured or tunnel path | Yes: wired first, then direct addresses, tunnel last | half a day |
| 4 | D114 | A group that never started fails the whole job | Drop that group and go on while another group trains | about 1 day |
| 5 | D20, D81, D82 | Judge a bfloat16 claim at bfloat16's bound | Yes, with the dtype taken from the job | 1 day, mostly built |
| 6 | release | Publish 0.12.11 or cut 0.12.12 | Done: 0.12.12 and 0.12.13 public (2026-12-09) | |
| 7 | I11, U20, U27, U28, U35, D62, S20, U52 | Smaller product calls | See section 7 | under a day each |

## 2. D119: what an ended job's files are kept for

**Evidence.** Seven cancelled SmolLM2-135M runs left 5.2 GB on the coordinator, and the eighth job was refused with a sentence nobody can act on from the dashboard (2026-11-18, reproduced with `netns_pair.py --scenario linger`).
No route, command or timer removes a job's files today.

**What each state still needs.**
A finished job's model is merged from its stage shards when it is downloaded (`JobQueue.artefact_sources`), so for `done` the final shards are the deliverable.
Its sync shards, step weights, Adam moments and resume files are not.
`rejected` and `failed` jobs are revivable (`REVIVABLE`), from their frozen resume point.
A `cancelled` job is not revivable by design (`JobQueue.cancel`: "a later re-submit starts clean").

**Recommendation.**
1. `done`: keep the final stage shards, the artefact's sources; drop sync shards, step weights, moments and resume files at settle.
2. `cancelled`: drop everything at settle.
3. `rejected` and `failed`: keep the resume point for 7 days, then drop it; the dashboard's Revive button disappears with it.
4. An owner route and command to drop one job's files now, and a problem code for a full coordinator disk that names how many GB the ended jobs hold.

**Accepted when** the linger scenario's eighth job is admitted after seven cancels, and a revived job still resumes inside its 7 days.

## 3. D100 and D111: speed as well as memory

**Evidence.** On SmolLM2-1.7B LoRA the GTX 1650 Ti took 2.06 s per layer per step and the RTX 3060 0.11 s, and a memory split left the fast card idle 98% of the run (D100).
The same job on node-a alone ran 3.3 times faster than split across both (D111: 6.3 s against 20.6 s a step).
Every worker reports `tflops: 0.0`, but each stage's `account.compute_s` over its layers and steps is a measured cost per layer for that machine, model and dtype.

**What others do.**
Splitting a chain of layers into contiguous stages so that the slowest stage is as fast as possible is the classic linear partition problem.
PipeDream's partitioner solves it by dynamic programming over layers and machines; HetPipe and Metis extend it to mixed GPUs under per-device memory limits.
With at most a few dozen layers and a handful of machines, the exact dynamic program costs microseconds, so no heuristic is needed.
[`HETEROGENEOUS_COMPUTE_2026-11.md`](HETEROGENEOUS_COMPUTE_2026-11.md) section 6 already proposed a per-stage time estimate in `solve`.

**Recommendation.**
1. Keep each machine's seconds per layer, by model and dtype, from `compute_s` (a cost model with a measured source, not a benchmark).
2. In `_assign_layers`, choose the contiguous split that minimises the slowest stage's time, subject to each stage's memory; a machine never measured falls back to today's memory weighting.
3. In `solve`, at a depth where the full count of groups does not fit, try fewer groups too, and compare arrangements by estimated step time where speeds are known (this is D111).
4. Leave a machine out when the plan without it is faster, and say so as the existing "left out" note does.

**Accepted when** unit tests on the two recorded jobs reproduce the measured choice (node-a alone for 1.7B), and a live two-machine run is on the owner's word (node-c's card is the pilot's).

## 4. D101 and D103: the order a stage dials its peer

**Evidence.** After a cable cut and restore, the next pipeline ran over a 47 Mbps tunnel with a 915 Mbps cable up beside it, because a probe measured the tunnel while the cable was down and re-measures only after ten minutes on an idle machine (D103).
With the cable gone, a peer on the same Wi-Fi was reached through WireGuard over the same radio, at 47 Mbps against 152 Mbps direct (D101).

**Recommendation.**
1. Wired candidates always first: D28 already says a cable "answers in microseconds or not at all", so trying it first costs nothing when it is down.
2. Then direct addresses of the same network kind, with a short connect timeout (about 2 s), so AP isolation costs two seconds once.
3. Then the measured path, then the tunnel host.
4. A measurement reorders candidates only within one kind.

**Accepted when** `netns_pair.py --scenario pipeline` with a cable cut and restore runs the next pipeline over the cable.

## 5. D114: a group that never started

**Evidence.** In a two-group LoRA, node-b's group failed to load its weights while node-a's group had trained 7 healthy steps; with no checkpoint yet the whole job failed.
An outer close already drops a group that does not arrive.

**Recommendation.** Drop a group that failed before its first step through the same path an outer close uses, and fail the job only when no group is left training.
The job's report names the dropped group and why.

**Accepted when** `netns_chaos.py` with one group's weights withheld finishes on the other group.

## 6. D20, D81, D82: arithmetic verification for bfloat16

**Evidence.** On `claude/d20` scenario 9 passed 5 of 5 once a claim names the dtype the stage computed in; the honest gap on SmolLM2-360M's first 17 layers is 1.9% at most against bfloat16's 15% bound.
The reverted producer had judged every honest bfloat16 claim at float32's bound and failed it.

**Trade-off.** At bfloat16's bound the check catches a stage that skipped or faked its work, not a subtly wrong one.
The alternative is to leave bfloat16 jobs unverified, which today is what happens anyway.

**Recommendation.** Yes: rewrite D14's sentence, merge `claude/d20`, take the dtype from the job on the coordinator and refuse a claim that disagrees (D82), then have the coordinator set the commit cadence and count a missing claim as unverified (D81).

## 7. Smaller calls

| Row | Recommendation |
|---|---|
| I11 | Reserve one of the eight serving rows for a person with no row yet: a lone heavy user loses one eighth, a newcomer never waits out a timeout |
| U20 | Change the consent text to what is true: addresses are held in memory to route traffic and shown to the pool's owner, never written to disk |
| U27 | The coordinator already serves its own release (`/release/{name}`); serve `install.sh` beside it, so a closed network installs from the pool |
| U28 | Add `dscp pair`, which prints a code from a terminal as the desktop app's request does |
| U35 | Default cache cap: a quarter of the volume's free space at first start, at least 10 GB and at most 60 GB, shown in the app and changeable |
| D62 | Privacy over availability: no succession word for a Tier 2 machine while a private job is unfinished |
| S20 | `status.json` at 0600 when the app and the agent run as one user, which is every install path today |
| U52 | Check the binary's owner where the volume keeps Unix ownership, and skip the check on a volume that does not (NTFS) |

## 8. The release

Closed 2026-12-09: 0.12.12 was published from `9b844d37`, then 0.12.13 from `d75b357e` with D100's earlier speed reading and D121's fix (the desktop package now carries the signed worker). 0.12.11 is superseded and stays unpublished.
