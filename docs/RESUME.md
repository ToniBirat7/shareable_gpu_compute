# Where we stopped: 2026-11-01

Read [`DECISIONS.md`](DECISIONS.md) for what is settled and why.
Read [`ROADMAP.md`](ROADMAP.md) for what is left.
Read [`reference/GOTCHAS.md`](reference/GOTCHAS.md) before touching the pool.

## The plan, from 2026-10-29

This is the order from here; the 2026-10-03 plan below stays as the record of how the sprints were built.
Everything a stranger needs (Sprints L to U) is built on `master`; what is missing is proof on real machines, the second half of M, R and S.

**Four rules that hold through every phase.**
- A claim is done when it ran on two real machines, not when a namespace test passed.
- One version per pool: no release reaches the pilot pool while a pilot job runs.
- Nothing this project needs lives only on node-a's NTFS data partition (2026-10-29: a crash left it dirty, Linux refused to mount it, two files of the pilot home went unreadable).
- Nothing of this project starts at boot on node-a; units there are started and stopped by hand.

### Phase 0: the shortened dry run, 2026-10-29 evening to 2026-10-30 16:00

The owner's word 2026-10-29: a short run now rather than waiting for Monday, judged with `pilot_verdict.py --nights 1`.
1. node-c's card free: nepali stopped by its owner, and its cron watchdog (`run_server.sh --watch`, every 5 minutes) commented out, since killing the process alone brought it back in 5 minutes.
2. The rate job (`d864906461a3`, 200 steps): it took two groups at once and ended in minutes, so the rate is read from its own record, not from two readings an hour apart as `design/PILOT.md` step 4 assumed.
3. The run's job: `steps` = 2 x steps per hour x hours to Friday 16:00; its id the first line of `~/.dscp-office-pool/interventions.log` on node-c.
4. node-a is off at night (the owner's laptop): that is the *departure* row, and node-c trains alone until it comes back.
5. The *nights* row cannot pass: the pool empties only when node-c goes, and node-c stays up. Read it as not exercised, not as a pass.
6. Friday 16:00: cancel, `pilot_verdict.py <job> --nights 1`, the verdict into `research/`; then nepali's owner uncomments the watchdog.
During the run nothing touches node-c but the intervention log and reads.

**Result, 2026-10-30.**
The rate job ended at 200 steps with node-a at 180 steps in 1741 s (372 an hour), held-out loss 2.29 to 1.55, 13 outer syncs and the adapter assembled; node-a went off before the run's job was sent, so the run was the day only.
The run (`8488d550846d`, 3350 steps) went from 11:23 to its cancel at 16:34: six rows PASS, *nights* not checked (`--nights 0`, now what that flag means), *no human intervention* read by a person (the log holds only the submit and the cancel), *nothing grows* under a day of snapshots.
The record is [`research/pilot-short-2026-10-30.json`](research/pilot-short-2026-10-30.json).
node-a's trainer failed at 16:14 with `No space left on device`: the root btrfs had every byte allocated (1 MiB unallocated) and its metadata near its 2 GiB, so writes failed with 17 GB shown free, and node-a's journal holds nothing from 11:22 to 16:11.

### Phase 1: in parallel with the run, no pool contact

- **Track A (Claude, the pool's only operator):** the run; merging the other tracks; this file, `ROADMAP.md` and `CLAUDE.md` (which is past its 50-line budget).
- **Track B (Antigravity), merged 2026-10-30:** the job planner's refusals carry `job-too-large` and a demoted machine's tier reaches the registry at once (job `3825a6a76ff2`'s empty `problem`), with tests; 20 documents corrected, each line against the code in a second round after the first invented facts; [`research/LITERATURE_2026-10.md`](research/LITERATURE_2026-10.md).
- **Track C (Codex, merged 2026-10-30, `5670151`..`5fad3c9`):** M part two: rung 4 (link-local first contact on a cable), rung 5 (mDNS on 5353, never required) and the role proposal (4.3).
  Codex's sandbox could not run a network test or commit; run outside it, three defects showed (the responder heard no multicast, the mDNS query lacked its root label, the URL dropped the link-local zone), fixed before the merge, and the package firewall profiles gained UDP 47615 and 5353.
  `test_join_cable.sh` 6 checks, `test_join_dns.sh` 7, `test_coordinator.sh` 71, pytest 2166, cargo 176. Not yet over a real cable between two machines.

- **From 2026-10-30 evening** the work is split three ways (Claude, Antigravity, Codex); the live lanes and the agents' messages are in `.convo/` (git-ignored, on node-a).

- **2026-10-31**: 0.12.6 published and on the pilot pool (Phase 2 below).
  Codex's C3 merged (`6299caa`): `coordinator upgrade` restarts the unit that runs its own coordinator; review moved the binary's path lookup before the upgrade replaces it.
  Antigravity's AG-1 (`ag/chaos`): a fault harness, `scripts/ops/netns_chaos.py`, and fixes found with it. Taken after review: a dataset damaged at rest is refetched (`6141261`), a sync upload the coordinator never got is sent again (`d0857ec`), the maker reclaims from a stand-in a person installed (`e913262`, as D37 says), and a reclaimed coordinator catches up to its machines' outer step (`182ed7c`). Scenarios 4, 5, 6 pass on the merged build.
  Sent back: excusing a yielded group at once (`3b19595`, which would undo `YIELD_GRACE_S` without evidence of a hang), `disk-low` on any trainer failure (`0ae0aba`), and the shutdown checks' tests, which set a process-wide flag (`d0493c9`).
  The owner's word 2026-10-31: a finished-job evaluation is unmetered, part of the job's agreed cost (D14, written `849411c`).
  Later the same day: AG-1's rework merged (`c3348ae`; scenario 3 now waits for real training steps before the pause, chaos 1-3 pass), the CPU regression eval in `verify.sh` (AG-2 Item 1), and the micro-benchmark built from real ARC-Easy and HellaSwag rows (Codex C4, `16140d8`; PIQA left out, its licence is unknown).
  The finished-job evaluation, coordinator side (`ag/evals`, `849411c`, [`design/EVALS.md`](design/EVALS.md)): `POST`/`GET /jobs/{id}/eval`, `eval-diverged` and `eval-degraded`; the run page shows it (Codex C5, `63467a9`). The torch image now pins the worker's transformers 5.8.1 (`395bdbc`), after a gemma2 test failed on an unpinned 5.22.1.
  Next in that lane: the runner (`ag/evals-runner`), which names a machine to evaluate a finished job with no hand step; its done-when cases run on the GPU before the pilot.

- **2026-11-01**: the evaluation runner merged (`ag/evals-runner`, fast-forward to `c6d7008`), after three review rounds.
  A finished LoRA job gets an evaluator with no hand step: the assignment poll answers `kind: "eval"`, the worker runs `trainer.py --eval` and posts the result, and a machine that dies, stops heartbeating (`DRAINING`) or overruns its deadline hands over to the next candidate; `eval_unavailable` says why when none can.
  Held-out perplexity only when the job's dataset has a holdout, from the same windows training scores (`select_held_out`).
  `netns_pair.py --scenario eval` 5/5 on the GPU (case 1: loss 2.57, perplexity 13.07, 47/100); `netns_pilot.py` 11/11 on the branch; cargo 189, pytest 2193, torch 2585.
  `48ec9f6`: `netns_switch.py` and `netns_pilot.py` read `DSCP_DATA`, so they run from a worktree.
  The owner's word the same day: the week starts now on 0.12.7, any day counts, both machines stay on, and every night both pilot workers are stopped by hand (`bash scripts/ops/pilot_night.sh`). The owner's balance left node-a's root 6 GiB unallocated.
  0.12.7 published (tag at `33bb0a5`, desktop 0.4.7); verify found `coordinator upgrade` failing with no user bus (C3, `6299caa`, merged without `test_align.sh`), fixed in `33bb0a5`. `wiped` and `image` were not run: they need about 12 GB on node-a's root.
  The pilot week started at 18:16 NPT: pool upgraded and switched (count 2, dispatchable 2, unmeasured 0, all 0.12.7); the rate job `5e645ec17161` gave 530 steps an hour per group and the first evaluation on real machines with no hand step (perplexity 4.15, micro-benchmark 61/100); the week's job is `15955223842d`, 99,300 steps, ending Thursday 2026-11-05 16:00.
  First night from 21:07 NPT (`pilot_night.sh evening`, both lines in the log); the job hibernated at step 1420. Next morning: `bash scripts/ops/pilot_night.sh morning` from node-a.
  Found the same evening (lane A8, branch `claude/sync-uplink`, not merged until measured under a rate limit): node-a trains 30 s an interval and waits 80 to 136, because it reaches node-c through Tailscale's relay (`blr`, a hard NAT on node-a, about 5 Mbit/s) and a checkpoint with its moments, 54 MB every 20 steps, shares that link with the sync. `barrier_idle`: floor 37%, node-a 36 points beyond (D35's criterion is 10). A direct Tailscale path is the owner's call, after the week.
  `91746bf` (Codex C6): a group admitted at a boundary clears the one-group limit warning.

- **2026-11-03**: Monday's and Tuesday's 07:00 mornings never ran (nobody at node-a), so the job hibernated at step 1426 from Sunday 21:07 until Tuesday 13:06, when the morning was made (node-c at once, node-a 30 minutes later).
  The nights row counts hibernate/wake pairs, so by Thursday 16:00 the week can show three (Sunday, Tuesday, Wednesday), not four; judging with `--nights 3` is the owner's word.
  `1a1cf05`, Antigravity's AG-3 walkthrough, Category A: `dscp` everywhere a person types it, `dscp provision` in doctor's remedies, `service install --coordinator` waits for the coordinator to answer before it says `dscp coordinator invite`, and a session with no user manager is told to run in the foreground. Category B (one-shot refusals as problem codes) was not taken: the catalogue is for conditions that stand, shown alike in `status.json`, the app and the page.
  `99ad8a2`, N8's bar: `status.json` `runtime_build` and the step on *This machine*; the agent rewrites its status during the build (the app had called it dead after 75 s), and a stop during the PyTorch download ends pip in a second and reads as stopped.
  Later the same day, with Antigravity away, its last lane taken by Claude: N6's scenario (chaos scenario 8, a group lost mid-span, on `claude/n6-lost-group`), run tonight after A8 and merged only if it passes; chaos scenario 4 now passes on a sync applied after the drop and a job done.
  `f596735`: `dscp status` prints a summary, `status --json` the document. `verify.sh --fast` all green on master.
  **Found on the pilot**: the job rolled itself back four times for noise (losses under 0.09 against EMAs of 0.004 to 0.021, three times the baseline) and each rollback ran about seven times, because a rewound stage that restarted was told to restart again (18 rewinds, 15 to 20 minutes of node-a's card per spike). Fixed on master (`de21d79`, a spike must also rise a nat; `4c2429e`, the rewound stage is not told again); the pool keeps 0.12.7 until Thursday. Still open: every rewind restarts Adam from zero (the rollback freezes the adapter, not its moments), and job `d864906461a3`'s stage record reads step 260 with `steps` 1.
  Research: [`research/RELAYED_MACHINE.md`](research/RELAYED_MACHINE.md) and register O16 (`3426cb0`): node-a is behind a hard NAT and neither router maps ports, so the relay is the path; a LoRA sync is 10 s over it and a 1B pre-training sync 35 minutes; the owner's three ways to a direct path; placement by the uplink the sync measures is the next build in that lane. The literature review's SparseLoCo, Scaling Laws and Eager Updates entries quoted figures their papers do not contain; corrected against the papers.
  **0.12.8, a hotfix on the owner's word (17:45 NPT)**: the job sat in the rollback loop on both groups from 16:42, with neither training; earlier loops had ended only when a progress post failed over the relay. `hotfix/0.12.8` is v0.12.7 with `de21d79` and `4c2429e` cherry-picked (cargo 189, pytest 2196, `test_align.sh` 14), signed, not published (tag `v0.12.8` local; assets in `$DATA/dscp/releases/v0.12.8` and node-c's `~/dscp-office-bin/release-0.12.8`). node-c's pilot coordinator and agent and node-a's agent upgraded by plain `upgrade` and restarted, two lines in the intervention log; by 17:50 both groups trained past the old step, both machines 0.12.8, no rewind since. **The post-pilot release is therefore 0.12.9**, from master.
  The desktop app, looked at against the pilot's live home: the Pool page draws a full bar under every job (it is the layer split, one stage a group), shows `step 199 of 200` for a finished job and `x 1 stages`; Network rounds 0.2 MB/s to `0 MB/s`; the nav hint for *This machine* is cut off. Next in that lane.

### Phase 2: after the verdict

1. ~~A release (0.12.5)~~ published 2026-10-30 (tag at `f02012c`, desktop 0.4.5): rung 3 end to end, the QR code, the Windows stop and firewall, `rustls` 0.23.46, Tracks B and C, and the fixes `audit.sh` asked for that day (Next 16.4.1, `rustls-webpki` 0.103.16, `webpki-roots` 1.0.11).
   `a6f0ab4` came after it: a cancelled job's checkpoint uploads held node-a's agent past systemd's 90 s stop on 2026-10-30 (`reference/INCIDENTS.md`).
   ~~0.12.6~~ published 2026-10-31 on the owner's word (tag at `8f7e967`, desktop 0.4.6): `a6f0ab4` and `baa7ff5`; `test_install` 17, `test_upgrade` 5, `test_align` 14, a namespace sync job done on the release binary; downloaded, sha256 and signature checked, latest.
   The pilot pool runs it, upgraded together the same day on the owner's word: the coordinator's binary by plain `upgrade` (not `coordinator upgrade`, which restarts `dscp-coordinator.service`, node-c's other pool), then `dscp-pilot-coordinator` restarted; node-c's agent restarted and aligned; node-a's binary upgraded in place. Read after, node-a's agent started by hand and stopped again: `count` 2, `dispatchable` 2, both 0.12.6.
2. The full dry run, running on 0.12.7 from 2026-11-01 18:16 (0.12.8, the hotfix, from 2026-11-03 17:45) to Thursday 2026-11-05 16:00 (job `15955223842d`), by `design/PILOT.md`; every night both pilot workers stop by hand (`pilot_night.sh`, about 22:00 and 07:00), judged with `--nights 4` as planned (three are possible after Monday was lost; see 2026-11-03).
   node-c's crontab, read 2026-10-31: no nepali watchdog line at all, so nothing brings nepali back; it is its owner's to restore after Friday.
3. T's capture between two real machines during a job (`tcpdump` on node-a needs root: the owner's).

### Phase 3: platforms and public

R needs a Windows machine or a Windows runner (NSIS) and a Mac; S needs CI's first run on a pull request, the image published, private reporting switched on, and the switch to public, after the pilot (D36). Each spends money or changes who can see the work, so each is the owner's word.

### Robustness backlog found 2026-10-29

- ~~`coordinator upgrade` restarts `dscp-coordinator.service` whatever `DSCP_HOME` says, so on a machine with two pools it restarts the other one and leaves its own on the old binary (found 2026-10-31 upgrading the pilot pool; worked around with plain `upgrade`). It should restart the unit whose `ExecStart` is this binary.~~ Fixed after 0.12.6.

- The repository (935 MB), `dscp/runtime` (6.8 GB) and the cargo trees (15 GB) are on the NTFS partition; moving them to btrfs needs the owner's word, since paths in configs and docs name `New Volume`.
- A GPU tenant can come back by itself: ~~step 1 of `design/PILOT.md` should check watchdogs too~~ it does (2026-10-30). DSCP sets no VRAM ceiling; the *foreign GPU load* guard exists and has not been seen yielding to a tenant that appears mid-job.
- ~~`pilot_verdict.py` fails the *nights* row where the anchor never sleeps~~: `--nights 0` leaves it not checked (2026-10-30).
- ~~node-a's root btrfs is fully allocated~~: the owner's balance left 4.88 GiB unallocated and turned on automatic reclaim (2026-10-30); step 1 of `design/PILOT.md` now checks `btrfs filesystem usage /`.
- ~~`design/PILOT.md` step 4's hour between two readings does not fit a job this fast~~: it reads the rate from the job's record (2026-10-30).

## The plan, from 2026-10-03

This section is the plan; everything below it is the record it rests on.
The design behind each step is [`design/ZERO_SETUP.md`](design/ZERO_SETUP.md), and its section 6 has each sprint's acceptance test.
The order of the sprints is D37's: **N, Q, O, T, U, P, R, S**.
A step is done when its *done when* is true on a machine, not when its code is merged.

**Where things stand.**
Sprints A to M (first part) are built; the two-machine dry run passed its first evening (job `e7ee6b883b2e`, 2026-10-02).
**v0.11.0 released 2026-10-04** (worker 0.11.0, desktop 0.3.0; tag at `1c5ce01`; signed, every asset checked after upload, latest on GitHub): Sprints L, M part one, `dscp storage`, the shared corpus, the streamed and verified transfers, the time account, Sprint Q, the version refusal, the problem catalogue and the installer's chooser.
Its binary, in two fresh homes on one card and on the trainer it carries, ran a two-group pre-train to `done`; its coordinator passes `test_coordinator.sh` (44 checks).
**It must reach every machine of a pool together, coordinator first**: a coordinator run from this binary refuses a worker at any other version.
node-c is reached from anywhere over Tailscale (node-a `100.121.115.47`, node-c `100.110.244.74`; ssh as `nworks-second`), so no step waits for the office network any more (2026-10-12).
**Sprint Q is built (2026-10-04)**: a model split across machines answers at `/v1/chat/completions` in OpenAI's shape, eight conversations to a pass, a key per person with a fair queue and a day's quota, adapters the pool trained attached per conversation, and a chat page.
Every step of it was accepted on node-a's one card with two workers; none of it has run on two real machines, with authentication on from the binary's coordinator, or above 360M.
N6's leased spans, N7's card and chooser, Sprint P's refusal at the door, Sprint O's catalogue and its reachability self-test are built; N8, P's self-upgrade and the rest of O (each interface tested in turn, the package opening the port) is left, each with its reason in its row.
**v0.11.1 released 2026-10-05** (worker 0.11.1, desktop 0.3.1; tag at `2462765`; signed, every asset checked after upload, latest on GitHub): the fix to a race that could stall a job in 0.11.0 (two sync uploads in the same second, `reference/INCIDENTS.md`), N6, the reachability self-test, `doctor --fix`, the refused machine shown to the owner, and an installer that never offers the disk Windows is on. Its binary ran a two-group job to `done` in `netns_pair.py --scenario sync` (job `de62ccff8c26`). Not deployed to node-a or node-c.
**Rehearsals re-run on v0.12.0's tree 2026-10-11, after O15 and the dial-back fix**: `netns_pilot.py` 11 of 11 (1462 s, no restarts, orchestrator memory 100 to 111 MB) and `netns_pilot.py --takeover` 7 of 7 (a stand-in after 277 s, trained again after 437 s, restarts 0).
**v0.12.0 released 2026-10-11** (worker 0.12.0, desktop 0.4.0; tag at `5d1dff5`; signed, every asset checked after upload, latest on GitHub): everything below that was marked as on `master` and not released, through the per-card ports (O15 step two), the owner's page certificate and `dscp coordinator upgrade`. Its binary ran a two-group job to `done` in `netns_pair.py --scenario sync` (job `2633ffafa22b`). It goes to a whole pool together, coordinator first; not deployed to node-a or node-c.
**Since v0.11.1, on `master` and not released (2026-10-05)**: Sprint O is finished (the job-side sentences, dial-back from every address, the package opening the port), and Sprint T is built but for the data plane: every route has an owner, dependencies are audited in `verify.sh` (18 stages), the parsers are fuzzed, a machine can be refused for good, one machine has a ceiling on what it asks, and the control plane is TLS pinned to the pool's key for the worker.
None of it has run on two real machines, and a release that carries it changes what a pool's machines say to each other at start (a second port, one above the coordinator's), so it goes to a whole pool together like any other.
**Since then, to 2026-10-07, on `master` and not released**: the data plane sealed (T), and Sprint U nearly whole: every machine holds the pool's state and roster, the pool signs who may coordinate, and when the coordinator falls silent the machines vote, the elected one coordinates by itself, every running agent follows it without a restart, the machine that made the pool does not coordinate a pool that moved on, and `dscp coordinator reclaim` takes it back (`reference/API.md`, *A machine in the pool's place*). All of it from the binary on loopback in `test_coordinator.sh`; none on two real machines.

**Replanned 2026-10-07. Next, in order:**

1. **Finish U**, in this order, each with its *done when* in the step list under Step 4:
   - a job in flight across a takeover, **passed 2026-10-07** in `netns_pilot.py --takeover`, Sprint U's acceptance test: every check, after four defects it found were fixed (`reference/INCIDENTS.md`, *The takeover rehearsal*). Two more had been fixed before the first run (a stage's sync giving up at the first error, and a row counted as an upload whose file the copy did not bring). On one machine's GPU in namespaces: not yet on two real machines;
   - D39's collection of a large job's weights from its groups. Read again 2026-10-07: the note that `<stem>.global-<step>.safetensors` accumulated one per outer step was wrong. The trainer deleted it as soon as it had loaded it, so there was nothing for a successor to collect. It now keeps the last one served and removes older ones (`worker/trainer.py`, `outer_sync`), which is what D39 decided. **Settled differently 2026-10-07**: a stand-in without a large job's global weights closes its next step on the plain mean of the groups, which at outer momentum 0 is exactly what collecting those weights and updating against them would give (`reference/API.md`, *A large job's weights at a stand-in*). Collecting is worth building only for a job with outer momentum, which D39 already says restarts at zero; **confirmed by the owner 2026-10-08 and recorded in D39**;
   - step 6, **built 2026-10-07**: a machine the pool said may coordinate builds the coordinator's environment on a thread while the pool answers (`vote.rs`, `prepare_runtime`); `test_coordinator.sh` checks it is there before the takeover. Found while writing `netns_pilot.py --takeover`, whose namespaces have no network at all;
   - reclaim fetching the stand-in's files before it takes the database, **built 2026-10-07**: the list rides in the sealed state, the files come in sealed pieces and are checked against it, and a running job keeps the stand-in's files only, the maker's own set aside (`reference/API.md`, *Taking the pool back*). Found by the review in `reference/INCIDENTS.md`, *A job in flight across a takeover, read before it was run*;
   - a stand-in asking whether a later one was chosen, as the maker does, **built 2026-10-07** (`reference/API.md`, *A stand-in asks too*);
   - U2: a corpus reaches a stand-in from the stages that hold it, and a stage on leased spans waits out a takeover, and an uploaded `file:` dataset is held by every standby, **built 2026-10-07**. `dscp follow <machine>` for a person's takeover on another machine, **built 2026-10-07**.
   - **The operator's token at a stand-in: settled 2026-10-08 by the owner** - it stays on the machine that made the pool, neither it nor a hash travels in the copy (D37). Nothing to build: that is how it works.
   - **Leads from the same review, not yet acted on**: `freeze_checkpoint` merging under the shared lock is **fixed 2026-10-07** (`reference/INCIDENTS.md`, *A freeze held the coordinator's lock*); `GET /jobs/{id}/requests` holding a server thread is not so (read 2026-10-08: it waits on the event loop, takes `Serving`'s own lock each 20 ms and the shared one once); the dashboard and desktop poll where `/api/v1/events` could tell them (both listen to it since 2026-10-08; the desktop app's window has not been run against a pool with it); a peer sync's key had no ephemeral exchange (T; it has since 2026-10-08, `peer.rs`); one GPU only, `nvidia-smi`'s first line (O15). Not taken: skipping the frame CRC on sealed frames, which changes the wire every machine of a pool must share.
2. **A release**: v0.12.0 was cut on the owner's word 2026-10-11 and carries T and U; it goes to a whole pool together, coordinator first.
3. **0.3**, the week: worth more than anything below. 0.2 and the two-machine takeover passed 2026-10-12 over Tailscale; the steps, with what to look for at each, are in [`reference/OFFICE_DAY.md`](reference/OFFICE_DAY.md). The pin fix they found is in v0.12.1.
   **Resume here (2026-10-12 night)**, details in `reference/INCIDENTS.md`, *Two-machine checks after v0.12.1*:
   - v0.12.1 released (worker 0.12.1, desktop 0.4.1, signed, verified after upload).
   - Done live: P (both 0.12.0 agents aligned themselves to the 0.12.1 coordinator); node-a as stand-in (2 of 2, term 8, 139 s, reclaim term 9, 0 restarts); Q3 and Q5 across two machines (2026-10-13: SmolLM2-1.7B, stage 0 on node-c and stage 1 on node-a, eight clients 6.5 times one client's tokens a second, a pool-trained adapter answering beside the base).
   - Fixes `d96527c` (heartbeat no longer waits on the replica file fetch) and `c22d60f` (one file that cannot be had no longer stops the rest of the copy) are in v0.12.2.
   - `quinn-proto` 0.11.17 to 0.11.19 in the worker's lock (2026-10-13: three advisories of 2026-09-14 failed `audit.sh`); v0.12.1 was built with 0.11.17. reqwest's HTTP/3 feature is not enabled here.
   - **v0.12.2 released 2026-10-13** on the owner's word (worker 0.12.2, desktop 0.4.2; tag at `458dce5`; signed, every asset checked after upload, latest on GitHub): the two fixes above, `quinn-proto` 0.11.19, and the Windows stop file (`e37184b`). Checked before: `test_install.sh`, `test_upgrade.sh`, `netns_pair.py --scenario sync` with the release binary. Run on two machines the same night (`reference/INCIDENTS.md`): both agents aligned from 0.12.1 at start and a two-group job ran 26 outer syncs.
   - **v0.12.3 released 2026-10-14** on the owner's word (worker 0.12.3, desktop 0.4.3; tag at `53f92e3`; signed, checked after upload, latest): `412d029` alone. Its path cannot be shown live until a pool on 0.12.3 is upgraded past it; `test_align.sh` holds it.
   - **`412d029`, in v0.12.3 and not in v0.12.2**: an agent in the pool that is turned away on its assignment poll aligns, where it ended. A machine under a unit was healed by the restart; one started by hand was not.
   - **Read before 0.3 (2026-10-14), against `design/PILOT.md`, *Before Monday*.** Ready: SmolLM2-1.7B on both machines; on node-c the hourly snapshot and the 03:00 backup timers, authentication enforced, 25 GB free.
     Not ready: the standing pool is weeks behind. `~/.dscp/bin/dscp-worker` on node-c and `New Volume/dscp/bin/dscp-worker` on node-a are builds of 1 October, and node-c's orchestrator on 8010 runs from a checkout.
   - **node-a's own unit named node-c by its office address** (`DSCP_ORCHESTRATOR=http://192.168.10.233:8010` in `~/.config/systemd/user/dscp-worker.service`), so at home it restarted every 30 s, 859 times by 2026-10-14. node-c answers the same port over Tailscale (`http://100.110.244.74:8010/health`, checked), from home and from the office alike. The change is a drop-in, `dscp-worker.service.d/tailscale.conf`, with that address. **Applied by the owner 2026-10-14**: the unit is running with 0 restarts, resumed its device and registered, and node-c's `/health` counts 2 registered and 2 dispatchable. At that start the agent could not listen on 47599 (`Address already in use`), so peers do not measure node-a until the unit starts again; nothing holds the port now.
   - **Full `verify.sh` on v0.12.3, 2026-10-14**: all 22 stages ok, the torch image, the dashboard, `wiped` and `image` among them.
   - **0.3 runs on a pool of its own, the owner's word 2026-10-14**: the 0.12.3 binary, over Tailscale, with 8010 and the standing pool left as they are. It is the pool every check since 2026-10-12 ran on, now under units.
     On node-c: `dscp-pilot-coordinator.service` (`DSCP_HOME=~/.dscp-office-pool`, port 47615, `http://100.110.244.74:47615`), `dscp-pilot-snapshot.timer` (hourly), `dscp-pilot-backup.timer` (03:30), `dscp-pilot-worker.service` (`DSCP_HOME=~/.dscp-office`).
     On node-a: `dscp-pilot-worker.service` (`DSCP_HOME=New Volume/dscp-office`). Binaries are in `~/dscp-office-bin` on both.
     The units are written by hand under names of their own, because `service install` refuses a machine that already has `dscp-orchestrator.service` or a hand-made `dscp-worker.service`: one machine, one pool, by design.
     Checked: 2 registered and 2 dispatchable on both pools at once; with the standing workers stopped, each pilot worker answered on 47599 and measured the other (0.5 and 0.2 MB/s over the tunnel).
   - **Two workers on one machine share one block of ports**, so whichever starts second cannot listen on 47599 and its peers do not measure it. Before the week's job: `systemctl --user stop dscp-worker.service` on both machines, then `restart dscp-pilot-worker.service`; start the standing workers again on Friday. Today the pilot workers hold the port and the standing ones run without it.
   - **No job on the pilot pool until node-c's own job (nepali) has finished**, the owner's word 2026-10-14. The pilot workers set no VRAM limit, so nothing is to be submitted before then, a rehearsal included.
   - node-c's runtime has no `pip` and no `datasets` (`could not add datasets`), so an `hf:` dataset does not stream there; the week's job reads a corpus on disk. Over the relay a link is 0.2 to 0.5 MB/s, so the job is the LoRA of `PILOT.md` and never a pre-train.
   - **The week's job is written and not submitted**: `~/.dscp-office-pool/pilot-job.json` on node-c, the shape `PILOT.md` gives (SmolLM2-1.7B, `lora`, `nf4`, `seq_len` 1024, `batch` 2, `recompute: block`, `loss_chunk: 128`, `eval_every` 50), on the 2 MB corpus the checks used. `steps` is 20000 as a stand-in: set it from Monday's measured rate. Monday's steps, the measuring job first, are in `design/PILOT.md`, *Monday morning, on the pilot pool*; every path `op.py` takes starts with `/api/v1` (a bare `/jobs` is the page, 404).
   - **`netns_pilot.py` at 0.12.3, 2026-10-14**: eleven of eleven (`research/pilot-rehearsal-2026-10-14.json`). nepali on node-c is a server (`serve.py`), so it does not end by itself: its owner stops it before Monday, the owner's word; nobody else does. It was still on the card at 10:31 on 2026-10-14, and node-c is no longer polled, the owner's word: look once on Monday before submitting. CI stays off, the owner's word, to keep the private repository's minutes.
   - **v0.12.4 released 2026-10-14** on the owner's word, which replaced "the week runs on 0.12.3" once `df1de53` was found (worker 0.12.4, desktop 0.4.4; tag at `e96825a`; signed, downloaded, sha256 and signature checked, latest): the snapshot reading its own pool's orchestrator memory (`df1de53`; 0.12.3 reads the standing orchestrator's on node-c), the nightly copy as one file (`373e2bc`), the agent sweeping stale status files (`1846f90`), five routes' docstrings (`12dc7d6`), every address in an invitation (`bb4e0a0`, `77c83ab`), `pilot_verdict.py` (`b8ed8c6`), cargo fuzz (`8ca229a`) and the desktop's `cfg(fuzzing)` (`966f09b`).
     Checked before publishing: full `verify.sh` 22 of 22, then on the release binary `test_install` 17, `test_upgrade` 5, `test_align` 14, and `netns_pair.py --scenario sync` (job done, two outer syncs).
     **The pilot pool ran 0.12.4** (0.12.6 from 2026-10-31, Phase 2 above), upgraded by the owner 2026-10-14 (`coordinator upgrade` with `DSCP_RELEASE_BASE=file://~/dscp-office-bin/release-0.12.4`, then a restart of `dscp-pilot-coordinator.service`, which `upgrade` does not restart itself). Both pilot agents aligned themselves from the coordinator, signature checked. Read after: coordinator and both agents 0.12.4, `count` 2, `dispatchable` 2, `unmeasured_links` 0, `gpu-vm` tier 1 and `tonibirat` tier 2. Stood down until Monday, the owner's word.
   - Open: 0.3, on the owner's word and a Monday to Friday window on node-c's card. node-a is Tier 2 in the pilot pool since 2026-10-14, the owner's word (`design/PILOT.md`, *Monday morning*).
4. **The rest of P**: the worker moving itself to the pool's version is built (2026-10-08); the coordinator's own upgrade is built (2026-10-11): `dscp coordinator upgrade`, no drain, on the owner's word.
5. **N8**, a Python of its own: built 2026-10-08, and the coordinator hands it on (an agent and a machine building the coordinator's environment ahead ask the pool before GitHub); the wheels through the coordinator are decided against (2026-10-11, the owner's word: a coordinator serving wheels runs code on every machine, and the files are gigabytes).
6. **What is left of T**: `cargo fuzz` on the Rust parsers (the Python readers are fuzzed by coverage in `verify.sh` since 2026-10-08; the desktop app's reads are sealed and the page says whether it is, since 2026-10-08). **`cargo fuzz` built 2026-10-14** (`worker/fuzz`, six targets, `scripts/ops/fuzz_rust.sh`; about 660 million inputs, no finding), so nothing of T is left.
7. **R**, then **S**. Read on 2026-10-14 at 0.12.3: the Windows `.exe` builds and the macOS clippy is clean (`reference/DEPLOYMENT.md` recipe); the lab image builds and runs; the history check passes; every manifest names Apache-2.0 and `audit.sh` holds it; the README and `SECURITY.md` were read against the code and three stale lines in each corrected. Left of S: CI back (not begun), the image published, private vulnerability reporting switched on, the repository made public; each is the owner's.
   **2026-10-15**: R, the Windows installer opens TCP 47599-47620 by port, since the trainer and peer sync listen from Python (`7f7dd81`), and the desktop app stops its agent by the file `agent-stop-<pid>` there, where it killed it (`a453e9d`); the desktop app passes clippy for `x86_64-pc-windows-gnu` (`reference/DEPLOYMENT.md`), and for macOS needs Apple's SDK. No NSIS bundle is built: no `makensis` here.
   S: CI is back on pull requests only (`da628bb`, `.github/workflows/ci.yml`: worker, desktop, orchestrator, audit), after a one-time `cargo fmt` (`95278b6`, root `rustfmt.toml`) that `verify.sh` now holds. It has not run on a runner yet.
   Same night: rustls 0.23.46 in every lock for four advisories of 2026-10-14 (`16ddf63`); the desktop app builds in `target-desktop`, since its sidecar copy had replaced the worker's debug build and every harness after a desktop build ran the old worker (`ecd8879`); a review of the night by Codex found six defects, fixed in `3fb9df3`.
   `verify.sh --fast` 16 of 16 at `ecd8879`, `join by DNS` among them; desktop test and clippy, and its Windows clippy, clean.
0.3 needs both machines for a week and the owner's word on node-c's card; nothing else waits for a place.
The cut between machines was checked again on 2026-10-03 ([`research/TENSOR_VS_PIPELINE.md`](research/TENSOR_VS_PIPELINE.md)): layers, never matrices, on a cable as well as on Wi-Fi; it added Q6, a note on Q3 and one row to what waits for hardware, and reversed nothing.

### Step 0: prove what is built but only unit-tested

| | What | Needs | Done when |
|---|---|---|---|
| 0.1 | **Done 2026-10-03** (job `c5de4beb090e`, `reference/INCIDENTS.md`). The shared corpus and the streamed uploads, as a real job | node-a's GPU, free | two workers with separate homes run one two-group job on a `file:` dataset; one log says `building it for the pool`, the other `bytes from the pool`; every outer sync closes; no `.tmp.` file is left in either home |
| 0.2 | **Done 2026-10-12** (job `9ef09441ac17`, `reference/INCIDENTS.md`; over Tailscale from home). The same across two machines | node-a and node-c | the same job with one group on each machine |
| 0.3 | The week of the dry run | both machines, Monday to Friday | [`design/PILOT.md`](design/PILOT.md)'s table, with the intervention log kept from the first minute |

### Step 1: Sprint N, what is left

In this order, because each one removes something a person still does by hand or a way a disk fills.

| | What | Needs | Done when |
|---|---|---|---|
| N1 | **Built 2026-10-03** (`DSCP_MAX_DATASETS_GB`, 20 unless set). A cap on `datasets/` and on the coordinator's `corpora/`, least recently used first | nothing | a corpus over the cap evicts the one used longest ago, never the one a job is about to read; one that went is built again by the next machine to ask |
| N2 | **Built 2026-10-03.** `dscp storage clear` and `dscp storage move` | nothing | `clear` empties what can be rebuilt and nothing else; `move` leaves a working home at the new root and refuses while a job runs |
| N3 | **Done 2026-10-03** (job `cf45925ba121`, `reference/INCIDENTS.md`: one upload and one download cut at 40 MB by a relay, both continued). A digest and a resume for sync shards, adapters and checkpoints, both ways | nothing; a real radio will show it again in 0.2 | a transfer cut at half is finished from where it stopped; a byte changed on the way is refused before anything reads the file |
| N4 | **Built 2026-10-03**, the fetch; the 2 GiB limit on upload stays until leased spans. A dataset fetched as a corpus is: streamed, resumed, checked | nothing | a worker never holds a dataset in memory |
| N5 | **Done 2026-10-04** (job `99a883c3f8f6`: the coordinator built, both workers fetched, neither built). A builder that fails gives up its claim (`DELETE /corpora/<key>.bin`); the coordinator builds at submission when it can, which is an uploaded dataset and a tokeniser on its machine | nothing | a job whose first builder is killed still gets its corpus from the second, without waiting out the claim; a job submitted to a coordinator with the tokeniser never asks a worker to build |
| N6 | **Built 2026-10-04** (`reference/INCIDENTS.md`, `reference/API.md`): where the coordinator holds the corpus a machine is sent the windows it is leased (`GET /corpora/<key>.bin/span`), with a digest, one fetch an interval, and the uploaded dataset goes only to a machine that builds. Accepted on one card with two workers (job `beca3b0337f5`): 41 KB at a time against a 240 KB corpus and a 428 KB dataset, leases contiguous to the end of the corpus. **Not run**: a group lost mid-run while reading spans, two machines. Leased spans with a digest per span (D25) | nothing | a machine fetches only the spans it is leased, and a group lost mid-run leaves no gap |
| N7 | **The card built 2026-10-04** (`reference/INCIDENTS.md`): the agent measures its folders every five minutes, writes the report to `status.json` and sends it, without the root, on its heartbeat; the app's *This machine* page and the web's machine page show one shared card, in the command's own rounding. **The chooser built 2026-10-04**, on the owner's word: `install.sh` asks at a terminal and otherwise takes the internal disk with the most room (`tests/integration/test_install.sh`). The storage card in the app and on the page; the root chooser | the owner, for the installer | the three surfaces show the same numbers as `dscp storage` |
| N8 | **The standalone CPython built 2026-10-08** (`reference/DEPLOYMENT.md`): a container with no Python provisions to the self-check and runs the coordinator. An agent with no runtime installs one before it joins (`runtime-building`); `datasets` is in every runtime, added in place to older ones (the netns harnesses share `$DATA/dscp/runtime`, so their next run adds it there). The coordinator hands on the Python it built on, and an agent fetches it from the pool first. The app shows the build by step (2026-11-03; the pool's page cannot, the machine is not registered yet). Left: the first step of a job in such a container (needs a GPU runtime in Docker). Standalone CPython, provisioning on first need with progress | network | a container with no Python reaches step 1 of a job with no command between install and training |

Sprint N is accepted by section 6's test: a wiped machine trains on a dataset nobody copied by hand.

### Step 2: Sprint Q, inference for many people

| | What | Needs | Done when |
|---|---|---|---|
| Q1 | **Done 2026-10-04** (`reference/INCIDENTS.md`: two stages on node-a, what no part covers under 0.7% of the wall clock). The time account: compute, codec, wire and wait, per step and per decoded token (D38) | nothing; two real machines will add the hop in 0.2 | every job's report carries the four numbers and they sum to the wall clock within 2% |
| Q2 | **Done 2026-10-04** on one card (`reference/INCIDENTS.md`: job `8feb146287fc`, SmolLM2-360M-Instruct cut at layer 21 between two workers, the `openai` package streaming from it). `/v1/chat/completions` and `/v1/models` on the coordinator, streamed (`reference/API.md`) | two real machines for the hop's latency | an unmodified OpenAI client streams an answer from a split model |
| Q3 | **Done 2026-10-04** on one card (`reference/INCIDENTS.md`: job `32870b501c82`, eight clients 6.8 times one client's tokens per second). Batched decoding with a static key-value cache per stage; the cache keeps a length per conversation that can move back. Cohorts not built: a pass costs the same with eight rows as with one on the model measured, so they would return nothing (`reference/API.md`) | **two machines done 2026-10-13** (6.5 times, `reference/INCIDENTS.md`); a model large enough that a pass grows with the batch | eight clients are answered from one placement, and tokens per second for all eight is over three times one client's |
| Q4 | **Done 2026-10-04** (`reference/INCIDENTS.md`: job `7a76e6cde811`, a ninth client answered at 5.5 s where first come first served gave 12 s; a key revoked mid-answer ended it and was refused next). A key per person, a fair queue, quotas (`reference/API.md`) | nothing | no client is starved under a ninth; a revoked key is refused at once |
| Q5 | **Done 2026-10-04** on one card (`reference/INCIDENTS.md`: adapter `a82702c11f76` trained by the pool, then answering as `SmolLM2-360M-Instruct:a82702c11f76` with the text the merged model gives; the chat page driven in a browser). Adapters attached at request time, per row of the batch; the chat page (`reference/API.md`) | **two machines done 2026-10-13** (`reference/INCIDENTS.md`) | an adapter the pool trained answers through the same endpoint |
| Q6 | **Not built, by measurement (2026-10-04)**: on node-a's card a token costs SmolLM2-135M 22.5 ms, 360M 25.2 ms and 1.7B 18.6 ms, so a draft from the target's own family costs a pass by itself and speculation would be slower (`reference/INCIDENTS.md`). What it needs is built: a cache length that moves back (Q3). Speculative decoding with a draft from the target's own family, on the machine that drives decoding; only if Q1 after Q3 shows one conversation's token still bound by per-pass cost | a draft several times cheaper per token than its target: a target at 7B or more, or a real link under each pass | the same tokens as greedy decoding without it, and one client's tokens per second over 1.5 times; switched off by itself when the batch is large enough that it slows the others |

Only after Q1 has numbers from Q3 is any kernel considered (D38): a part over 5% of a token, written for NVRTC inside the trainer, with the PyTorch path kept beside it.

**What Q1's first accounts said** (2026-10-04, two stages on one card, a veth for a cable):

- Nothing is over D38's 5% except waiting: the int8 codec is 2.2% of a step at most, the wire 0.5%.
- In training the wait is the pipeline's bubble, a quarter to a third of the run at two microbatches, 44% on the smaller of two unequal stages; more microbatches is the lever.
- In decoding each stage is idle 44% and 57% of the time, which is what Q3's batch fills.
- The account itself: the parts are in `reference/API.md`, it settles one training step in ten because settling every step cost up to 2.3%, and `wait` at one end holds the link's latency until the other end's account is read beside it.

Why Q3 and Q6 and not tensor parallelism: a stage that waits while a token is on another stage is filled with other people's tokens (Q3), then with a draft's guesses (Q6), and neither adds a round trip.
Slicing matrices across machines adds 56 round trips a token at 7B (`research/TENSOR_VS_PIPELINE.md`).
The cohorts in Q3 are split only when Q1 shows a pass's compute growing with the batch; before that they return nothing.

### Step 3 onwards

| Sprint | The first thing to build | Accepted when (section 6) |
|---|---|---|
| O | **The catalogue and its first seven codes built 2026-10-04** (`reference/INCIDENTS.md`): `daemon/problems.json` is read by the coordinator and compiled into the worker; a machine's problems are a list in `status.json`, ride its heartbeat, are on `/workers`, and one shared component draws them in the app and on the machine's page; `dscp status` prints the same sentences. Raised today: the pool not answering, another version, a pool that forgot the machine, a refused registration, a refused pairing, a disk nearly full, a home on USB. **The reachability self-test built 2026-10-04**: a machine asks to be dialled back at start and every ten minutes, says `port-closed` with its firewall's command when it is not, and the planner makes it the dialling end of every link; `netns_pair.py --scenario reach` runs it with a real firewall and a GPU job (nine checks). **`doctor --fix` built 2026-10-05** (`reference/DEPLOYMENT.md`): leftovers of a dead build cleared, a runtime that cannot run a job rebuilt, a unit whose binary is gone rewritten, the rest listed with its remedy. **Each address tested in turn, and the package opening the port, built 2026-10-05** (`reference/API.md`, *Dialled back*; `desktop/src-tauri/linux/`): the agent asks from every address with a route to the pool and says `port-closed-on` when one is closed beside one that is open; the `.deb`/`.rpm` carries a `ufw` profile and a `firewalld` service and applies them where a firewall is on. Not run on a machine with two addresses on the pool's network, nor installed under a live `ufw` or `firewalld`. **The job-side sentences built 2026-10-05** (`reference/API.md`, *A job that cannot be placed*): five codes, kept with the job, drawn on its page. **A refused machine is shown to the pool's owner, built 2026-10-05** (`reference/API.md`, *Turned away at the door*): kept an hour, the owner's alone, drawn on the Fleet page. The catalogue of problems and the reachability self-test | each row of section 5's table shows the same sentence on the CLI, the app and the page |
| T | **Begun 2026-10-05**: every route has an owner (`tests/integration/test_route_owners.py`, 73 routes; it found the pairing route looking a device up before checking a token), and dependencies are audited in `verify.sh` (`scripts/ops/audit.sh`; anyio, cryptography, pydantic-settings, starlette, crossbeam-epoch, rustls and Next upgraded). **The parsers that read a stranger's bytes are fuzzed in the suites, built 2026-10-05** (seeded mutation, `tests/unit/test_wire_fuzz.py`; two decoder defects found and fixed). **Refusing a device for good built 2026-10-05** (`dscp coordinator refuse|admit`, `reference/API.md`): holds against the key and the name at every door that gives a token. **A quota per machine built 2026-10-05**: 6000 requests a minute per worker token, `429` past it. **The control plane is sealed for the worker, built 2026-10-05** (`reference/API.md`, *Sealed*): TLS on port+1 with the pool key as its own certificate, pinned in `worker/src/pin.rs`; `test_coordinator.sh` joins, registers, recovers and is refused over it. **The cipher measured 2026-10-05** (`reference/INCIDENTS.md`): ChaCha20-Poly1305 at 14 to 21 times gigabit on one core, so the seal is the default when built. **The stage handshake no longer sends the job's token, 2026-10-05**: a nonce from each end and a MAC over both, which is also where the seal's keys will come from. **The data plane is sealed, built 2026-10-05** (`reference/API.md`, *Sealed links*; `reference/INCIDENTS.md`): X25519 in the greeting and ChaCha20-Poly1305 on every frame, `cryptography` added to a runtime in place by `provision` and by an agent at start, files between groups sealed in `peer.rs`, `sealed` on each boundary and `not encrypted` on the page where it is not; `netns_pair.py` taps the cable and reads nothing. **The desktop app's reads are sealed, 2026-10-08** (`worker/src/pin.rs` compiled into the app; the agent publishes the key it pinned as `status.json` `pin`). The page says in its header whether it is encrypted, 2026-10-08. **Left**: the page is still plain; a capture between two real machines; node-c's runtime gets the cipher when its agent next starts on this version | a capture of a job and a prompt shows no activation, weight or text |
| U | the replica as a snapshot per outer close, then the election by a majority of the **last known roster** | the coordinator is killed mid-interval and the job finishes on the elected machine |
| P | **The refusal built 2026-10-04** (`reference/INCIDENTS.md`): a worker says its version when it registers, the binary's coordinator knows its own, and another version is answered 409 with both versions and `dscp upgrade v<pool's>`; the sentence reaches the owner in `status.json`, and `/workers` shows each machine's version. A coordinator run from a checkout enforces nothing. **The self-alignment built 2026-10-08** (D36; `reference/API.md`, *A machine turned away aligns itself*): the coordinator serves the signed release it is, a worker turned away replaces itself from there and starts again, once per version; `test_align.sh` 10 checks. The desktop app says so on *This machine* and in a notification. The coordinator's own upgrade (`dscp coordinator upgrade`, 2026-10-11): the signed release in, the unit restarted at once, no drain (the owner's choice); the restart of a real systemd unit is not exercised by a test. Left: two real machines. The pool's version in registration | a worker one version behind is aligned before its first assignment |
| R | the Windows worker and its graceful stop | section 1's test with a Windows laptop as person two |
| S | CI first, public last | a stranger completes section 1's test from the README |

### Step 4: Sprint U, succession, in steps

The design is `design/ZERO_SETUP.md` 4.12 and D37. In this order, because each step is useful by itself and the next one stands on it.
Found while reading for it (2026-10-05): the database is half a megabyte and holds no weights, only the paths of the files that do, so a copy of the database is not yet a pool that can be resumed; and it holds join codes that are still good for minutes, which a copy must not carry.

| | What | Needs | Done when |
|---|---|---|---|
| U1 | **Built 2026-10-05** (`reference/API.md`, *The pool's state on every machine*; `test_coordinator.sh` holds a joined machine to it, from the binary, over the sealed port). The replica of the database: the coordinator numbers its state (a term and a sequence), gives a consistent copy to a machine of the pool that asks with what it has, and every agent keeps the latest in `data/replica/` | nothing | a standby's copy opens, passes `quick_check`, and holds a job submitted one heartbeat before; a copy that arrives damaged is not kept |
| U2 | **Built 2026-10-05 for a job's own files** (`reference/API.md`, *The files the rows name*): listed with digests, fetched by an agent when its copy changes, and a store opened on a copy finds them. An uploaded dataset of an unfinished job is listed and fetched too (`datasets/`); its corpus is not copied, one that is not there is built again by the next machine to ask (N1). Jobs over `DSCP_REPLICA_MAX_GB` (2) are held by no standby, by decision (D39): a successor asks the groups for the global weights they were last served, which is part of U5. The replica of the files: what the database names for unfinished jobs (the weights at the last outer close, resume points, corpora), by digest, a standby pulling only what it lacks | U1 | an orchestrator started on a standby's replica resumes a hibernating job with no file missing |
| U3 | **Built 2026-10-05** (`reference/API.md`, *Who is here*; `daemon/succession.json`): the roster in every copy and at `GET /replica/roster`, the two facts a machine alone knows on its heartbeat, the rule in Python and Rust against one set of cases, and `dscp status` saying where a machine stands. A battery ranks below none, which 4.12's list did not say and its eligibility did. The roster and the rank: who was heartbeating at the snapshot and the facts the rank is made of, with one rule computed the same in Python and in Rust from a shared fixture | U1 | both give the same order for the fixture, and a laptop on battery ranks below a lab machine on a cable |
| U4 | **The statement built 2026-10-05** (`reference/API.md`, *By whose word*): signed by the pool for each machine that could coordinate, carried in its roster row and in every copy, verified in Python and in the worker against one fixture, and said by `dscp status`. **Left for U5**, because it needs the ballots: a worker accepting or refusing a coordinator by it. Authority by certificate: the pool's key signs, for each standby, that this device may coordinate this pool; the statements ride in the replica; a worker checks one against the pool id it has held since it joined | U3 | a worker accepts a coordinator that shows a statement and a majority of ballots, and refuses one that lacks either |
| U5 | **Half built 2026-10-05** (`reference/API.md`, *A machine in the pool's place*; `test_coordinator.sh` kills the coordinator and takes the pool over from the binary, 60 checks). Built: the ballot, the roster the pool signs, the claim and its count in Python and in the worker against one set of cases (`daemon/election.json`); `dscp coordinator takeover`, a person's word with one machine left; a stand-in coordinating on its own key, repeating the pool's words and inviting nobody; an agent finding it at its start and following it by the claim. **And the vote (U5b steps 1 and 2, same day)**: three heartbeats unanswered and a machine that may coordinate stands on the pool's port; one more and every machine gives one ballot, on disk before it is sent, to the best candidate it can dial; a majority of the roster is a claim `takeover` starts with and every machine follows. `test_coordinator.sh` leaves the agent alone with a dead coordinator and it is elected by its own ballot in a roster of one. **And step 3 (2026-10-07)**: the elected machine starts the coordinator by itself, as its agent's child, and a candidate nobody chose in a minute stands aside or stands again at the next term. **And step 4 (same day)**: every running agent goes where the pool went without a restart, and one started during the silence waits and votes. `test_coordinator.sh` (61 checks): the agent that elected itself follows the coordinator it started, sealed on the key the claim names. **And step 5's first half**: the machine that made the pool finds it has moved on and does not coordinate it (62 checks). **Left**: moving the pool back to its maker, a job in flight across a takeover, the rest of U5b (below), and D39's collection. (Also D39: for a job no standby holds, the successor collects from each stage's machine the global weights it was last served, `<stem>.global-<step>.safetensors`, at the step the groups agree on. Corrected 2026-10-07: the trainer deleted that file once loaded, so a stage held none; it now keeps the last one and removes older ones. The outer momentum is not there and restarts at zero.) The election: a majority silent for 90 s, one signed ballot a machine for the best candidate it can dial, a majority of the last roster to win, the winner starting a coordinator on its replica at the next term; with two machines, a person's *Take over this pool* | U2, U4 | `netns_pilot.py`: the coordinator killed in the middle of an interval, a partition with it on the small side, two machines with one lost, and the old one returning |
| U6 | Following: workers follow the highest term they can verify, an old coordinator that returns stands down, and a join link made before still works | U5 | the coordinator's process is killed in the middle of an interval and the job finishes on the elected machine with no restart and no person |

Found by reading for U4 to U6 (2026-10-05), and to be settled in the step named:

- **U4, the statement**: the pool's key signs `DSCP-COORD-V1:<pool id>:<device id>:<device key>:<expires>` for each machine of the roster that could coordinate, and the statement rides in its roster row. Seven days, renewed at every copy, so a weekend without the coordinator still has an heir and a machine refused on Monday is no heir by the Monday after. Checked on both sides against one statement made by `Pool(bytes(range(32)))`, as the TLS pin is.
- **U5, the sealed port of a successor**: a worker pins the pool's TLS to the pool's own key (`worker/src/pin.rs`), and a successor does not have that key. Its certificate has to be its device key, accepted only with its statement and the ballots.
- **U5, tokens**: a worker's token is a MAC under the coordinator's secret, which is not in a copy and must not be. After a takeover every token is void and each machine comes back by its key (`/devices/resume`), which is what already happens when a coordinator restarts.
- **U5, a job no standby holds** (D39, amended 2026-10-08): closed on the groups' mean at a stand-in, built; nothing is collected.

Settled while building U5's first half (2026-10-05), and what they leave:

- **A majority is of the roster the pool signed**, not of the list a candidate holds: a machine that takes over cannot be the one that says how many it had to convince. The pool signs the list again only when it changes, so every machine holds the same word, and a claim counted against an older list than a machine's own is refused.
- **A stand-in has less than the pool had, on purpose**: it invites nobody and gives no machine the word that it may coordinate; it repeats the pool's. So a pool that has lost the machine that made it runs its jobs and serves, and grows again when that machine returns or the pool is moved on purpose. Seven days after the pool last spoke nobody can take it over, and a stand-in started again after that refuses to start. Both were told to the owner as what would be built unless said otherwise (2026-10-05), and the owner confirmed both in their own words the same day.
- **A claim a person made binds that person's machine only.** Another machine's agent says who took over and by how many and stays where it is. What it needs is a person's word there too (`dscp follow <machine>`, built 2026-10-07), or an election.
- **Found by the first run from the binary**: an agent kept the roster only when the pool's state changed, so on a quiet pool it held the roster from before its first heartbeat, in which it has no copy and no word from the pool. It keeps it at every heartbeat now (`reference/INCIDENTS.md`).

U5b, what the vote itself still needs, in the order it would be built:

1. **Noticing. Built 2026-10-05** (`worker/src/vote.rs`): three heartbeats unanswered (90 s). A machine that could coordinate and holds the pool's word starts answering on the pool's port as a candidate; every machine waits one more heartbeat, so every candidate that is alive is answering before anybody votes.
2. **Voting. Built 2026-10-05**: a machine asks the candidates in the order of the rule, takes the first it can dial whose copy is not older than its own, and gives it one ballot at the term the candidate stands at, written to disk before it is sent so that it is never given twice. It sends the roster word it holds with it, and the candidate shows the newest it was given. A candidate with a majority writes the claim, and `takeover` there starts with it.
3. **Winning. Built 2026-10-07**: a candidate holding ballots from more than half of that roster starts coordinating as `takeover` does, by itself: the coordinator is its agent's child, started again by the agent if it stops and at the agent's start after a reboot. One that has held the floor for a minute without them stands aside when another machine it can dial is standing, and stands again at the next term when none is; each place down the order waits one heartbeat more. The worker's tests have four machines where the best candidate is reached by half: it stands aside, the second stands again at the next term and is elected by all four, and nobody gives two ballots at one term.
4. **Following without a restart. Built 2026-10-07**: from the third unanswered heartbeat a running agent looks for whoever coordinates the pool as it does at start, and every client in the process goes there from its next request (`client::follow`: one address and one pin for the process, which a client checks before each request). An agent started while the pool is silent waits and takes part. **Not run and not known**: a trainer in flight. The supervisor's uploads and syncs go through clients that follow; what the trainer's own process holds of the old coordinator has not been read.
5. **The old coordinator returning. Built 2026-10-07**: it asks every machine of its last roster for a claim before it serves and every minute while it does, and if one is elected at a later term it does not coordinate (exit status 3, which the unit does not restart). **Taking it back is a person's word**, `dscp coordinator reclaim` on the machine that made the pool, and not automatic: a laptop that comes and goes would move the pool each time, and each move voids every token. The maker asks for the stand-in's state with a request its pool key signed in the last two minutes and an X25519 key; the stand-in answers with its database sealed under AES-GCM to that key, over a key exchange it signs with the device key its claim names, and then stops and sets its claim and database aside; the maker keeps its own database beside the one it takes and starts at the next term on the pool's key, and every machine follows it there. The files the stand-in's rows name come back with it, by digest, before the maker coordinates (run on two machines 2026-10-12: 22 files, 114 MB).
6. **The runtime. Built 2026-10-07**: a machine the pool said may coordinate builds the coordinator's Python environment on a thread while the pool answers, so while the network is there, unless its training runtime already serves; it tries again hourly if that fails, and a build an agent stopped half-way is swept at the next.
7. **A stand-in that a later vote replaced. Built 2026-10-07** (`8fa163a`): whoever coordinates asks every minute, maker or stand-in, and a stand-in that finds a later term sets its claim aside and stops (`tests/integration/test_replica.py`). Not run on real machines: it needs three.

Known of step 3 and not settled: a stand-in started this way has no unit of its own, so it lives as long as the agent's; and two halves of a network that cannot reach each other raise the term every few minutes for as long as it lasts, electing nobody, which is right and is noisy in the log.

Known of steps 1 and 2 and not run: more than one real machine (three voters in one process, over loopback, is what the worker's tests have); two candidates that each hold a minority, which step 3's standing aside is for; and a home that is not the maker's on the maker's own machine, which would take the pool's port from a coordinator that restarts after 90 s (only the test has such a home).

What U does not do with two machines is choose by itself: one machine is not a majority of two, so the pilot on node-a and node-c gets the button, not an election.

### What only the owner can do

- **GitHub private vulnerability reporting** (Settings, Security), which `SECURITY.md` already points people to.
- **Other tools that push to `master`** run `./scripts/ops/verify.sh --fast` first.

### What waits for hardware

| Waits for | What |
|---|---|
| Both machines for a week | 0.3 (node-c's card free of other work, on its owner's word) |
| A switch and three machines | `sync_path: auto` across real ports (O11 step 3) |
| A second laptop and a cable | O11 levels 2 and 3 ([`reference/CABLE_TEST.md`](reference/CABLE_TEST.md)) |
| About 23 GB on node-c, and asking first | a 14B split; nothing above 14B has run, so every figure for 30B and beyond is arithmetic |
| A machine with two cards | O15: a card selector for the probe, the guard and the trainer (**built 2026-10-08**, `DSCP_GPU`; not yet run on a machine with two), then one worker per card (built 2026-10-11), then layers across the cards; tensor parallelism only if Q1's account on that machine asks for it |
| A Windows and a macOS machine | Sprint R |

## One paragraph

v2.0's first seven sprints are built, and five of them are accepted on real hardware.
A job can now sleep through an empty pool, grow and shrink while it runs, and resume from a checkpoint taken at a different topology.
Each machine holds its own key, and the dashboard has a participant portal.
v0.8.0 of the worker is released and signed (2026-09-23), with the Linux desktop app's `.deb` on the same release under the same signature.

**Since 2026-09-23 the direction is wire + Wi-Fi** (D28, `design/HYBRID_NETWORK.md`): the cable carries what is heavy, Wi-Fi carries everything else, and nobody configures an address.
Sprint J is built and accepted in software on two namespaced machines with a link-local-only cable: pre-training, LoRA fine-tuning and inference each run across the cable, fall back to Wi-Fi when it is pulled, and the outer sync crosses it to an orchestrator on the cabled machine.
The outer step's arithmetic left interpreted Python (D29): 107.9 s to 9.2 s at 362M and two groups, bit-identical.
What it has not had is **two real laptops and a real cable** - that is O11, and it is the next thing to do when the hardware is at hand.

**Also 2026-09-23, Sprint K** (D30, D31): tensors cross the wire as raw bytes (4 MB encodes in 42 us, not 2153 us; the channel went from about 1 to 1.35-2.0 GB/s; harness losses bit-identical), and every faster protocol was measured or argued out - Python is under 1% of a generated token.
The **desktop app** exists (`desktop/`, `design/DESKTOP_APP.md`): a Tauri tray and window over the worker, built from the dashboard's own components, shipping the static worker beside it, pausing through the guard, pairing a browser in one click, 40 MB in the tray.
Linux only so far; Windows and macOS are O13.

**2026-09-24**: O11 level 1 passed on two real laptops (0.11 ms and 58 MB/s over the cable, against 3.2 ms and 6-14 MB/s on Wi-Fi), and D32 made int8 training boundaries available (half the bytes, inside the noise floor at 3 and 6 stages; opt-in until O14). Details below and in `research/WIRED_LINKS.md` §10-11.

**2026-09-28, node-a and node-c (node-b unavailable):** O1 answered (outer momentum hurts: 6.517 / 6.557 / 6.608 at mu 0 / 0.5 / 0.9, so `mu = 0` stays and Sprint H is unblocked); O14's LoRA half answered after finding that per-token int8 cost a pretrained model +0.028 (the codec now scales per 32 values, and LoRA on SmolLM2-1.7B at nf4 is inside its noise floor); and a loss-spike rollback now restores the checkpoint it chose, which it never did (stages keep their previous checkpoint; `reference/INCIDENTS.md`).
**Later 2026-09-28, Sprint H (D33):** a group that misses an outer step is folded into the next close at `w(s)/G`, refused past 4 steps or when it points against where the others went, and the trainer keeps Adam's moments unless re-seeded.
A first version from another agent applied the delta on arrival and was rewritten after four defects reproduced (`reference/INCIDENTS.md`).
**O4 answered the same day:** keeping Adam's moments across a sync beat resetting them, 6.313 against 6.538 held-out, twelve times the noise floor.
**And D34, int8 outer syncs:** `sync_codec: "int8"` halves both directions of every outer sync (143 MB against 269 MB at 135M); the weights, not deltas, measured inside the noise floor (6.319 against 6.313).
**And the first two-machine split on node-a and node-c** (orchestrator on node-c:8010, because node-a's firewall admits 47600 but not 8010): Qwen3-4B QLoRA at nf4 with int8 boundaries, node-c layers 0-26 and node-a 26-36 plus the head, 30 steps at 5.0 s/step over the LAN with no restarts; and generation of the same model at bf16, which node-a cannot hold alone, split 0-29 / 29-36 at 35-36 tokens/s with coherent text. Setting it up found the planner refusing a 14B the pool could hold (`reference/INCIDENTS.md`), fixed.
**And Sprint H accepted:** one group stopped for two outer steps, merged at `s = 2`, held-out 6.303 against 6.313 with nobody late. Setting it up found that a group that fell behind stayed behind in its labels, fixed in the same change.
**2026-09-29, the 7B split, both ways** (303d4cb deployed on node-a and node-c): Qwen2.5-7B QLoRA at nf4 with int8 boundaries, node-c layers 0-20 and node-a 20-28 plus the head, 40 steps at 1.95 s/step over Wi-Fi, 4.2 and 2.6 GB of VRAM, node-a holding only shards 3-4.
Held-out loss stayed flat (2.298 to 2.314): 40 steps of FineWeb teach a model pretrained on such text nothing measurable, so the run proves the split, not learning.
Generation at nf4, node-c 0-23 / node-a 23-28, greedy: 42-44 tokens/s, coherent text, 4.0 and 1.9 GB of VRAM against the planner's 9.4 and 4.8 GB.
**It also found that a Wi-Fi boundary was reported as a cable** (`reference/INCIDENTS.md`); fixed in the worker (3b174ad), deployed by the user the same day.

**Later 2026-09-29, Sprints F and G accepted** on node-a (two workers with their own keys, the portal in Chromium), after seven fixes: a device's credit lost after its first job, participation never recorded, `job_state` never published for worker-reported transitions, a failed job's survivor training on, `route` links refused, and in the portal a chip that said Working for any attached machine and six pages that scrolled sideways at 320 px (`reference/INCIDENTS.md`).
Deployed by the user (7a35c1e), then **accepted across node-a and node-c**: one device id per key on both orchestrators, resume by signature over the LAN, pairing on both machines, a two-group run crediting each device, a cancel stopping both within 7 s. The link probe now says `over wireless` where it said `wired`.

**Later still, Sprint I run on node-a and node-c (D35), and not accepted**: node-c's barrier wait fell from 64.3 s to 23.3 s at rate 2.96, but 12.5 s of it (15.7% of wall clock) was still beyond node-a's, against a 10% criterion. Per-update time did not see node-a's dearer interval (its upload over Wi-Fi, its slower eval at every close) nor the first interval, which runs at 1. Rates now level each group's measured fixed cost too (D35); and after that fix (eea7fff, deployed by the user) **Sprint I is accepted**: node-c's wait beyond node-a's fell from 55.2% of wall clock with rates off to 0.0% with them on (rate 3.32, 407 extra updates), held-out 2.5676 on both groups. What each machine still waits, about 15%, is the sync's own transfer.
**And O14 answered:** the timed two-machine Wi-Fi pre-training run on SmolLM2-135M at seq 2048 (2 stages split 0-24 on node-c and 24-30 on node-a) dropped step time by 38.6% (1.1647 s/step to 0.7150 s/step) and halved wire transfer (568 MB to 303 MB), exceeding the one-third criterion; `boundary_codec: "int8"` is now the API's default.
**Then D34 timed, and a supervisor defect found by it**: int8 syncs saved 5% of a two-group 135M pre-train over Wi-Fi because the supervisor uploaded each 540 MB checkpoint inline, ahead of the sync. Checkpoints now go behind the sync on a thread, latest wins, no duplicate at the end: node-a's run fell from about 119 s to 91 s plain and 72 s with int8, which is now the default (`reference/INCIDENTS.md`). Deployed by the user and checked the same night: a pre-train submitted with no codec settings ran int8 at both the boundary and the sync, each sync ahead of its checkpoint, node-a at 69.3 s.
O5 measured without disturbing either machine: same fingerprints after reboots, a kernel and module change, and with no network interface; only a driver version update is left.

**2026-09-30: v0.9.0 released** (worker 0.9.0, desktop 0.2.0, signed; latest on GitHub, every asset checked against the signed sums after upload). Cutting it found that a worker installed from any release had no trainer: only `deploy.sh` ever put `trainer.py` and `daemon/` on a machine. The binary now carries both (`reference/INCIDENTS.md`, 7a0f985); a fresh home ran a job with nothing but the release binary. node-a and node-c still run the 918217b binary: `./scripts/ops/deploy.sh node-a node-c` brings them to 0.9.0, and is the first step before the dry run.

**2026-09-30, later: preparing for the wire, and v0.10.0.** The pilot tests over Wi-Fi, but the lab will be cabled to switches, and on a switch every outer sync goes through the orchestrator's one port.
`scripts/ops/netns_switch.py` now builds a shaped gigabit switch out of namespaces (shaping works unprivileged after all) and measured that at 362M: the hub's step 51-107 s for 2-4 groups at bf16, 21-50 s at int8, against 3-9 s for the same machines exchanging among themselves.
So the **peer outer sync** is built (`design/PEER_SYNC.md`): the groups of one wired island average among themselves, owners' shares stitched on the orchestrator to the byte, and anything doubtful is the hub. It is **off by default** (`sync_path: "auto"` turns it on). With `--train`, three real workers ran it on the shaped switch, barrier wait 16.8-19.0 s against 22.3-23.8 s through the hub on 60 MB shards, and survived a pulled cable.
Building it found four defects outside it, all fixed (`reference/INCIDENTS.md`): **a machine that vanished at a sync boundary was never condemned** (the job never finished), a single-stage group never averaged its final norm, colliding link probes made a gigabit switch look like Wi-Fi, and a lost close race answered 409 on int8.
**v0.10.0 released** (worker 0.10.0, desktop 0.2.1; signed, every asset checked after upload, latest on GitHub; a fresh home trained 10 steps on the release binary alone). `gh` here is logged in as two accounts and the active one is not the repository's: publish with `GH_TOKEN=$(gh auth token -u ToniBirat7)`.
**node-a and node-c still run the 918217b binary; deploy 0.10.1** (below), not 0.9.0 or 0.10.0.
`dist/dscp-cable-kit.tar.gz` predates today's trainer and `daemon/` changes: rebuild it (`./scripts/ops/cable_kit.sh`) before handing it over.

**2026-09-30, night: the pilot rehearsed, and v0.10.1.** With no cable to test, the pilot's week was rehearsed in software (`scripts/ops/netns_pilot.py`: a Tier 1 anchor and two laptops on Wi-Fi-rate links, a LoRA job, two compressed days of departures, a closed lid and a night). It found eight defects that would each have failed the dry run, from laptops never joining a job on one anchor to a job failed on its first morning and laptops paid wrongly (`reference/INCIDENTS.md`); after the fixes every check in PILOT.md's table passes (`research/pilot-rehearsal-2026-09-30.json`). **v0.10.1 released** with them (worker 0.10.1, desktop 0.2.2; signed and verified; a fresh home ran a lone LoRA group that synced on its own). The cable kit was rebuilt from the same tree.

**2026-10-01: standing aside rehearsed, two more defects, and the zero-setup plan.**
node-c's worker was still yielding to another process on its card, and node-a's had yielded on battery the night before, so the rehearsal gained that event: a 20 s pause, a laptop aside for 150 s, the anchor aside for 150 s while the laptops train on.
Those held with no restart.
The run found two other defects (`reference/INCIDENTS.md`): a room that said goodbye one group at a time was **rejected** instead of put to sleep, and the orchestrator's memory grew with every group that joined (108 to 150 MB in two compressed days; glibc's per-thread arenas, not a leak, 84 to 92 MB with one arena).
Both fixed; all eleven checks pass.
**Deployed to node-c the same night** by the user's session, and its orchestrator and worker restarted (health answered with a fresh tick count; the worker still yields to `nepali-v6`).
Doing it found that `deploy.sh` never copied `scripts/ops/orchestrator.py`, so a fix in the launcher would not have reached node-c, and that copying over a running binary fails with `Text file busy`; both fixed in `deploy.sh` (staged and renamed, on the local branch too).
A full `verify.sh` is green again on a disk with room (2,220 torch tests, including the corpus test the full root disk had been excluding).
**[`design/ZERO_SETUP.md`](design/ZERO_SETUP.md)** is the plan for open-sourcing as a framework nobody configures: the audit of today's manual steps, the design, Sprints L-S, and six decisions it needs from the owner.
node-a's `dscp-worker.service` was found stopped and **disabled** (stopped 2026-09-30 23:57 after yielding on battery): enable and start it when the dry run begins.

**2026-10-01, late: D36 decided, and Sprint L built.**
The owner adopted all six of `ZERO_SETUP.md`'s decisions (D36; D8 and D28 carry dated amendments).
**Sprint L is built and passes `verify.sh`**: `dscp coordinator` starts the orchestrator and its web page from the binary alone, in an empty home, on port 47615; it makes its own secrets; `dscp coordinator link` signs the owner's browser in; `dscp service install --coordinator` writes the units; the program is `dscp`, with `dscp-worker` kept as the file and an alias.
The dashboard is now also a static export (`DSCP_EXPORT=1 npx next build`), and its two dynamic routes became `/runs/view?job=` and `/me/device?id=`.
`scripts/ops/orchestrator.py` is a shim over `daemon/coordinator.py`, so `deploy.sh`, `pool.sh` and the rehearsals are unchanged.
**Not released and not deployed**: the worker binary changed (new subcommands, the carried pages), so the next release is 0.11.0, and its `.deb` has not been rebuilt with the `dscp` shim (`tauri.conf.json`, untested until that build).
node-c runs the 2026-10-01 fixes from earlier in the day and does not need this to start the dry run.

**2026-10-02: Sprint M, first part: a machine joins from a link.**
The dry run was still blocked (node-c yielding to `nepali-v6`), and node-a's card was in use by the owner's speech server, so nothing that needs a GPU was run: no rehearsal, and no release, since a release is checked by training with it.
Built instead, and all of it without a GPU: `dscp coordinator invite` (and *Add a machine* on the Fleet page) makes a link and a `GPU-XXXX-XXXX` code; `dscp join <link>` has the coordinator prove the pool's key, enrols this machine's key, and writes `pool.json` with nothing secret in it; `dscp agent` and the new `dscp service install` then need no environment at all.
An invitation expires, fixes the tier, and cannot take a name another machine holds; a joined machine registers with its own key, and comes back by it after the coordinator restarts.
The link opened in a browser is the coordinator's join page with the two commands on it.
`tests/integration/test_coordinator.sh` grew from 20 to 35 checks and covers all of that from two empty homes.
**It found a Sprint L defect**: `/api/v1/endpoints` answered 500 from every coordinator the binary started, for want of `psutil` in the environment it builds (`reference/INCIDENTS.md`); fixed, and every argument-free route is now asked once by the test.
The desktop app's Settings has the same thing as one field, *Join a pool*, and stops showing the hand-set coordinator, name and secret once joined (`design/DESKTOP_APP.md`).
The Fleet page lets the owner make a machine an anchor or a contributor, which is the web half of 4.3.
`design/ZERO_SETUP.md` 4.2 says what was built, what the plan did not foresee, and what is left for the second part.
The shared secret and `DSCP_ORCHESTRATOR` work exactly as before, so node-a and node-c need nothing changed for the dry run.

**State at close of 2026-10-01**: everything committed and pushed; nothing of ours running on node-a; its `dscp-worker.service` is stopped and disabled until the dry run. node-c's orchestrator is up and its worker still yields to `nepali-v6`.

**State at close of 2026-09-30, late**: the pilot's preconditions are done, by the user's session (not re-checked by the agent, whose read of node-c was refused).
0.10.1 is deployed on node-a and node-c, and `dscp-worker doctor` passes on both with trainer `e4d89ea93be35b67`.
node-c runs `dscp-orchestrator.service` (0.0.0.0:8010, authentication enforced) and `dscp-worker.service` as `systemd --user` units under linger, with `dscp-backup.timer` and `dscp-snapshot.timer` enabled and each run once.
node-a runs `dscp-worker.service` as a user unit, enrolled with node-c; leave it running.
SmolLM2-1.7B (3.4 GB) and the FineWeb corpus are on both machines.
**The dry run is not started**: node-c's worker yields to `nepali-v6` (not ours, never stop it), and D16 admits a job only with a healthy Tier 1 anchor.
node-a: 15 GB free on the data partition, 2.5 GB on `/` (other projects' Docker, left alone); nothing of ours to clean.

**State at close of 2026-09-30**: everything committed and pushed, v0.10.0 tagged. Nothing of ours runs on node-a; GPU free; every test run's directory removed and both cargo debug trees dropped. node-a has 18 GB free on the data partition and 4.1 GB on `/`: root's loss today is Docker (other projects' images and build cache, about 2.6 GB more than this morning), left alone. node-c's orchestrator is the user's process on 918217b; its worker is stopped.

**State at close of 2026-09-29, late**: everything committed and pushed. node-c's orchestrator is running on 918217b (the user's process); node-c's worker is stopped; nothing of ours runs on node-a. Both GPUs free, every test run's shards and outputs removed. Free: node-a 18.6 GB, node-c 30 GB.
The Qwen2.5-7B corpus (`008780a5...bin`, 8.3 MB) is still in `$DATA/o1-a/datasets/corpora`, and node-c holds the SmolLM2 FineWeb corpus (`08bfce...bin`, 254 MB) too.

**`dist/dscp-cable-kit.tar.gz` was rebuilt on 2026-09-29 from 1fb1c13** (it records its commit in `BUILT_FROM`); rebuild it with `./scripts/ops/cable_kit.sh` whenever the trainer or `daemon/` changes again, before handing it to the second laptop.

## Done, and how each was accepted

| Sprint | What it delivers | Accepted |
|---|---|---|
| A | A job may hibernate through an empty pool instead of failing, and a dying job pays its contributors | on node-a, 2026-09-07 |
| B | A worker says goodbye on shutdown; sessions and a measured duty cycle | SIGTERM to empty pool in 2 s, against ~150 s for the detector |
| C | A new group joins a running job at an outer-sync boundary | on node-a, 2026-09-08 |
| D | A departing machine excuses its group instead of restarting the job | on node-a, 2026-09-08, G went 3 to 2 with no restart |
| E | Checkpoints are complete (optimiser, RNG, manifest) and outlive their topology | `G=3, P=1` checkpoint resumed as `G=2, P=2` |
| F | Ed25519 device identity, pairing codes, live events over SSE | node-a, then node-a with node-c, 2026-09-29, after four fixes; reboot shown 2026-09-29 (O5); a different subnet not yet |
| G | The participant portal: `/join`, `/me`, a device's own history | keyboard walk in Chromium and 320 px, 2026-09-29, after three fixes |
| I | A faster group takes more updates a step, levelled on each group's whole interval (D35) | node-a with node-c, 2026-09-29, after one fix: node-c's wait beyond node-a's 55.2% to 0.0% |

O2 is answered: an outer step at 362M and two groups costs 107.9 s, of which 97% is the averaging loop and 2.9% is bytes.

## The detail behind the plan

What each step of the plan above rests on, kept in the order it was learned:

1. **The two-machine dry run passed its first evening** (2026-10-02): job `e7ee6b883b2e`, SmolLM2-1.7B LoRA as two groups on node-c and node-a over Wi-Fi, 1,000 steps in 2,580 s, 49 outer steps, 0 restarts, 0 failed syncs, credits settled, both adapters uploaded, an empty intervention log (`reference/INCIDENTS.md`). The job before it (`be83fe71d963`) ran on node-c alone because it was submitted without `recompute: block` and `loss_chunk: 128`, at which a group needs 7.85 GB; the planner now names a machine too small for a group.
   What is left of the dry run is the week: the same job with `steps` set from this rate (about 1,400 steps an hour with node-a in it), Monday to Friday, with the intervention log kept from the first minute.
   node-a's unit sets `DSCP_GUARD_GPU=0`, so it does **not** stand aside for another process on its card; the owner's speech server has to be stopped first, or node-a paused (`dscp-worker pause`).
   **The preconditions, for the record** ([`design/PILOT.md`](design/PILOT.md) *Before Monday*), then the two-machine dry run. Done 2026-09-29: 918217b deployed and node-c's tables rebuilt (`tables_rekeyed=["losses", "adapters", "resume"]` at startup, every row kept); the 1,000-step check passed (a two-group 135M pre-train on node-c's rebuilt database: shards flat at 4.1-5.2 GB from step 79 to the end, the result downloaded, 0 restarts, held-out 7.70 to 5.89); `backup_db.py` and `pilot_snapshot.py` written and run once on node-c. Done 2026-09-30, late (kept for how the pilot is set up):
   - **Both ends as systemd services**: `packaging/systemd/dscp-orchestrator.service` on node-c and `dscp-worker@.service` there; node-a as the user unit `dscp-worker.service` (`reference/DEPLOYMENT.md`). Installing units on node-c is the user's to do or to authorise; starting processes there has been refused to the agent.
   - **Authentication on**: `DSCP_ENROLMENT_SECRET` and `DSCP_OPERATOR_TOKEN` in the orchestrator's unit, the secret given to both workers.
   - **Backup and snapshot scheduled** on node-c: `packaging/systemd/dscp-backup.timer` (nightly) and `dscp-snapshot.timer` (hourly, every unfinished job); both units assume the orchestrator unit's paths, so adjust them together.
   - **node-c's disk**: 14 GB free on 2026-09-30, down from 30 GB the night before, and none of it DSCP's (`~/.dscp` is 17 GB, unchanged). The pilot needs the 1.7B weights (3.4 GB) there; Qwen3-4B (7.6 GB in `~/.dscp/models`) is unused by the pilot and the first thing to remove if space is short, the user's call.
   - **The job**: SmolLM2-1.7B at nf4, LoRA all-linear r=16. With `recompute: block` and `loss_chunk: 128` a group is 1.83 GB at seq 1024 and batch 2 and fits node-a; the weights (3.4 GB) are on neither machine and need fetching to both. `steps` set from Monday's measured rate.
   - Then **Monday to Friday**, with the intervention log kept from the first minute.
2. **Release 0.11.0** (worker 0.11.0, desktop 0.3.0) with Sprints L and M's first part, the planner's warning and `dscp storage`. **The owner has to say so in their own words, or run `./scripts/ops/release.sh v0.11.0` themselves**: on 2026-10-02 the build was refused to the agent as a production deploy, and an approval pasted from another assistant's text is not one. A release is checked by training with it; `release.sh` exports the dashboard first; rebuild the `.deb` and check `/usr/bin/dscp` is in it; then run `test_coordinator.sh` against the release binary (`DSCP_WORKER_BIN=dist/...`), and rehearse once with the binary's coordinator (`netns_pilot.py` starts the checkout's). Then deploy it to node-a and node-c.
3. **The owner's direction of 2026-10-02 is D37**, and the plan is [`design/ZERO_SETUP.md`](design/ZERO_SETUP.md) 4.9 and 4.12 to 4.15: any machine can coordinate, chosen by a vote of the machines; one folder tree on every machine under a root a person chooses; a dataset chosen once and split by the pool; inference as a service for many people at once; both planes encrypted; the binary stays the product and a container image is for lab servers. **Build order: N, Q, O, T, U, P, R, S.**
   - **Sprint N, started**: the tree and `dscp storage` are built (`worker/src/storage.rs`, 2026-10-02), and **nobody copies a corpus by hand any more**: the first machine to need a job's corpus builds it and gives it to the coordinator, the rest fetch it (`GET`/`PUT /corpora/<key>.bin`, `reference/API.md`), streamed, resumed by range when cut, digest checked before a trainer sees it. Shards, adapters and checkpoints are written beside and renamed in `trainer.py` (one helper, `whole`, and a sweep of what a killed trainer left), and sent from the open file by the worker; run in a job on node-a's GPU on 2026-10-03, and they still carry no digest and are retried whole. Proven by tests on each side and against a real coordinator on one machine (300 MB each way under a second, 80 MB held); run on 2026-10-03 as two workers with separate homes on node-a (one `building it for the pool`, one `bytes from the pool`); **not yet across two machines**. Next in it: the coordinator building at submission, leased spans instead of the whole file, a failed builder giving up its claim; the cap on `datasets/` and the coordinator's `corpora/`; `storage clear` and `move`; the card in the app and on the page; then standalone CPython and provisioning on first need.
   - **D38 (2026-10-02)**, after two outside blueprints (`research/EXTERNAL_REVIEW_2026-10-02.md`): low-level code and custom CUDA go where a job's time account shows over 5% of a step or a token, as a kernel compiled by NVRTC inside the trainer and never from the supervisor; every large transfer is streamed, resumable and verified (`design/ZERO_SETUP.md` 4.16 has the table of which are not yet); the program identifies the machine. The codec is 1.3% of a step and a hop under 1% of a token, so the first optimisation is batched decoding, not a kernel. The 5% is a proposal for the owner to change.
   - **Sprint Q next**: the time account for a decoded token first (4.16), then the OpenAI-compatible endpoint with batched decoding, a key per person and a fair queue.
   - **Sprint M's second part, 2026-10-14**: the `dscp://` scheme (the desktop app's Join card, a person presses Join) and rung 3, the `_dscp._tcp` record with the pool's four words (`daemon/words.txt`; the code is sent only after the pool proved its key and the person typed yes). Still open: the cable and mDNS rungs (the four words are ready for them), the role proposal, and a click with the package installed and a lookup against a real campus DNS.
   - **2026-10-15, overnight, on the owner's word**: rung 3 end to end in a namespace of its own (`tests/integration/test_join_dns.sh`, 7 checks, a stage of `verify.sh`; `efbc296`), which found the no-terminal refusal carrying two runs of fourteen spaces; the QR code at a terminal, read back with `zbarimg` in `test_coordinator.sh` (`1830b5b`, `9ffb04d`). Refusing a device for good moved to Sprint T.
   - Also open, and needing no decision: CI from Sprint S. `SECURITY.md` tells people to use GitHub's private reporting, which the repository's owner has to switch on (Settings, Security, *Private vulnerability reporting*). node-c can move to invitations whenever its owner chooses: `--pool-key` defaults to beside the database, so its orchestrator makes a pool key at its next restart, and the shared secret keeps working.
4. **The wire, once a switch and three machines exist** (O11 step 3, `design/PEER_SYNC.md` build step 5): the same job with `sync_path` `hub` and `auto` across real ports, then `auto` as the default. Until then `netns_switch.py --train` (about 2 minutes) and `--drill` (about 14) re-check it on node-a. (A group lost after the others finished used to cost a restart; fixed.)
5. **O5 is closed but for a driver version update** (2026-09-29: same digests on both machines after reboots, a kernel and module change, and with no network interface at all). Nothing to schedule: after the next `nvidia-utils` upgrade on node-a, run `dscp-worker identity` and compare with `5a64f9c06c1ed1a961f7e0e752178a8c`.
6. **A 14B split, only after asking**: it needs about 23 GB on node-c, and the 7B shards are gone. How the 7B ran, which is how any split on these two machines runs:
   - Orchestrator on **node-c:8010** (node-a's firewall admits 47600 but not 8010; port 8000 is another project on both machines), from a scratch copy, because `deploy.sh` does not move `pyproject.toml` or `scripts/`: copy `pyproject.toml`, `uv.lock`, `README.md` (hatchling refuses without it), `daemon/`, `worker/trainer.py` and `scripts/ops/orchestrator.py` to `~/demo/repo`, `uv sync --no-dev`, then `uv run --no-dev scripts/ops/orchestrator.py --host 0.0.0.0 --port 8010 --db ~/demo/demo.db`.
   - Workers: node-c `DSCP_HOME=~/.dscp DSCP_NODE_ID=node-c DSCP_ORCHESTRATOR=http://192.168.10.233:8010 DSCP_REPO=~/demo/repo DSCP_TIER=1` (its LAN address, not 127.0.0.1); node-a from `$DATA/o1-a` with `DSCP_ORCHESTRATOR=http://192.168.10.233:8010 DSCP_GUARD_GPU=0 DSCP_GUARD_TEMP_C=89`.
   - Job: `dtype nf4`, `seq_len 512`, `mode lora`, `recompute block`, `loss_chunk 128`, `boundary_codec int8`, `eval_every 10`, the FineWeb spec with `max_documents 2000, holdout 0.1`; node-a needs only the shards its layers are in.
   - node-c's runtime has no `datasets` package: build a corpus on node-a (`daemon.data.prepare.prepare`) and copy the `.bin`; the key is machine-independent.
   - Cancel with `DELETE /api/v1/jobs/{id}`; stop workers with SIGTERM, never `pkill -f` over ssh (it matches its own command line).


**In parallel, as soon as a second laptop and a cable are in hand: O11 on hardware** ([`design/HYBRID_NETWORK.md`](design/HYBRID_NETWORK.md), [`research/WIRED_LINKS.md`](research/WIRED_LINKS.md)).
**[`reference/CABLE_TEST.md`](reference/CABLE_TEST.md) is the procedure**, in three levels: `link_check.py` (any OS, Python only: does the cable carry DSCP's frames intact, and how does it compare with Wi-Fi), then both workers finding the cable, then `cable_compare.py` (the same jobs over the cable and over Wi-Fi).
`./scripts/ops/cable_kit.sh` packs everything the second laptop needs into one file, because the repository is private and there is no SSH.
The tools were accepted on 2026-09-24 in `netns_pair.py --scenario compare`.
**Level 1 then passed on real hardware the same day** (node-a and a student's laptop: 0.11 ms and 58 MB/s each way over the cable, against 3.2 ms and 6-14 MB/s on Wi-Fi, 585 MB intact; O11 has the caveats).
Next time, in order (and add `cable_compare.py --int8` to level 3: O14's last half, the step time that makes int8 the default): the second laptop frees 15 GB (or sets `DSCP_HOME` on a larger disk); both join the *same* Wi-Fi network name; rebuild and hand over the kit (`link_check.py` changed); level 1 again for one run with both paths, plus `ethtool` and iperf3; then levels 2 and 3.
Between test days nothing is left listening or allowed through the firewall; `CABLE_TEST.md`, *Security, and between test days*, is the checklist.
What better hardware would open is `research/WIRED_LINKS.md` §10: a gigabit switch next (a direct cable joins two machines; D21's workloads need 3-5 stages), not a faster cable; faster links only for the outer step, which then needs a ring (ROADMAP).
node-c is a VM, so wiring it needs whoever runs its host; node-b's owner has to configure its interface.

**Later on 2026-09-24, with no second machine: D32.** The question was whether a custom transfer protocol would help; D30 already says no, and `research/WIRED_LINKS.md` §11 ranks what would.
The top lever was the number of bytes per boundary, so a job may now ask for `boundary_codec: "int8"`: half of bf16's bytes, measured inside the noise floor at 3 and 6 stages (`scripts/ops/bench_boundary.py`), and half the bytes end to end in `netns_pair.py`.
It is opt-in until O14 (a LoRA A/B, then a timed two-laptop Wi-Fi run). Same day: pre-training jobs serve their `config.json` beside the weights (loads with `from_pretrained`), and a resumed run stops at its step target.
**On the next hardware day, add to the list above:** one two-stage pre-train over Wi-Fi with `boundary_codec` `none` and then `int8`, comparing s/step (O14).

**Then: Windows and macOS (O13)**, worker and desktop app together. The networking code is portable and the app's installers are configured (NSIS with the firewall rule, a macOS bundle with the Local Network string); the worker builds for both from Linux since 2026-10-09 (a Windows `.exe` linked, macOS checked; `reference/DEPLOYMENT.md`, *Building for Windows and macOS*) and has run on neither. The graceful stop on Windows, where there is no SIGTERM, is built and not run there (2026-10-13): the agent makes a file the trainer watches for and takes as that signal (`daemon/utils/stop.py`, `tests/unit/test_stop.py`), then `taskkill /F` after the same grace. Before it the agent ran `kill`, which Windows does not have, so a trainer there would never have been stopped.

**When on campus Wi-Fi with two laptops: O12**, whether the access point honours the AF41 mark on inference links; if not, the mark goes (D30).

**To re-check wire + Wi-Fi without a second machine**: `uv run scripts/ops/netns_pair.py --scenario pipeline` (seven checks, about seven minutes on node-a's GPU) and `--scenario sync` (four checks). Build the worker from `worker/` first.

Measured and unfixed, and worth doing whenever they block something:

- **The planner over-estimates a full-weight stage by 13-22%**, re-measured 2026-09-29 (SmolLM2-360M, seq 1024, batch 1: 4.82 GB planned against 3.95 GB peak allocated without recompute, 3.67 against 3.26 with `block`). It was 60% on 2026-09-04, before the weight stopped being counted twice. What is left is summing stored activations and full gradients, which peak at opposite ends of the backward pass; charging only the larger would under-estimate `block` by 11%, so the sum stays until a better model of the overlap is measured.
- **Every group waits out the outer step's averaging**, 9.2 s at 362M and two groups (was 108 s before D29). The orchestrator answers other requests meanwhile (`test_the_event_loop_answers_while_the_outer_step_is_averaging`).
  What is left is reading float32 shards off disk.

## How to pick up O1

The `mu = 0` run is done and recorded in [`research/o1-results.json`](research/o1-results.json): held-out 6.5079 and 6.5264, nine outer steps, nothing excused, nothing restarted.

1. Start an orchestrator from the repo against the experiment's database:
   `uv run scripts/ops/orchestrator.py --host 127.0.0.1 --port 8000 --db "$DATA/dscp/data/o1.db"`
2. Start two workers on node-a with homes `$DATA/o1-a` and `$DATA/o1-b` (both symlink `dscp/bin`, `dscp/repo`, `dscp/runtime` and `dscp/models`, so deploying to `dscp/` deploys to both), node ids `o1-1` and `o1-2`, and **`DSCP_GUARD_GPU=0`** plus `DSCP_GUARD_TEMP_C=89`.
   The GPU guard is off because two workers on one card would otherwise read each other as a stranger's load.
3. Run `uv run scripts/ops/o1_momentum.py --mu 0.5 0.9 --steps 500 --sync-every 50 --eval-every 50 --patience 5400 --shards "$DATA/dscp/data/shards"`.
   It keeps the recorded `mu = 0` run, writes after every run, clears shards between runs, and prints `NOT COMPARABLE` if a run excused a group or restarted one.

`$DATA` is `/run/media/tonibirat/New Volume`, and the space in it is why every path above is quoted.

## Rules that each cost a run to learn

- **Deploy the binary, not only `daemon/` and `trainer.py`.** A job field that crosses the assignment JSON also has to be parsed by the Rust struct in the installed binary.
  Check the trainer's own command line, not the API's reply.
- **Stop the trainer before its supervisor.** A supervisor that goes first leaves the trainer blocked writing to a pipe nobody reads, where it cannot act on SIGTERM; `kill -9` on a trainer wedges the GPU until reboot.
- **Clear `$DATA/dscp/data/shards` between runs.** A 135M two-group run holds about 3 GB there at a time.
- **Record comparability beside every number.** Three O1 runs were thrown away for four different defects, and every one was loud in the orchestrator's log and silent in the job's own report.

## The data partition lost a night of writes, and git with it

On 2026-09-09 the partition that holds this repository reached 98% full and ntfs3 stalled freeing space.
Everything written after about 22:40 that night never reached the disk: two commits' worth of the local branch ref, git's index, four files in the working tree, and the deletes of 6 GB of checkpoints.
The last pushed commit captured `RESUME.md` as 11,109 bytes of zeros.
All of it was repaired on 2026-09-23 from the pushed history, which was intact apart from that one file, and this document was rewritten.

**Keep that partition well clear of full**, and treat `df` hanging as the sign it is happening: use `stat -f "$DATA" -c %f` instead, which does not block.

## The corpus

**127,249,409 tokens** of `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, as 124,267 windows of 1,025 tokens in a 254 MB file.
The submit body that reproduces it is:

```json
{"source": "hf:HuggingFaceFW/fineweb-edu", "config": "sample-10BT",
 "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
 "max_documents": 120000, "holdout": 0.1}
```

at `seq_len: 1024` with SmolLM2's tokeniser, and its cache key is `08bfce3335cc8d4ae4d9cb784b8fe303`.
**Record the spec, not the digest**: an earlier key for byte-identical content could never be hit again once the spec behind it was lost.
Neither GPU node has the `datasets` package, so build a corpus with `scripts/ops/ingest.py` and copy the `.bin` across.

## Verify with one command

`./scripts/ops/verify.sh` runs ruff, mypy, both test images, cargo build, test and clippy, the install and upgrade tests, the contrast audit, and tsc.
