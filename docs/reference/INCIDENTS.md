# Incident log

Dated entries: a defect found on real hardware, what it cost, and what now guards it.
Moved out of `CLAUDE.md` on 2026-09-16 to keep the per-session instructions small.
[`GOTCHAS.md`](GOTCHAS.md) is the same material organised by topic for someone operating the pool;
this one is organised by when it was learned, which is the order the reasons make sense in.

## An int8 stage loaded the whole model to keep a third of it (2026-12-10)

**The first live D100 run (`b2d0151ff301`, Yi-1.5-6B-Chat LoRA at int8 on node-c and node-a) failed before step 1: node-a's stage, layers 19 to 32, planned at 3.34 GB, ran its 6 GB card out of memory at 5.4 GB while loading.**
`load_stage` streamed only a stage's own tensors for the plain dtypes and nf4; int8 still went through `from_pretrained`, which quantises the whole model onto the card before a stage can drop a layer.
So an int8 job whose whole model did not fit one card failed on every machine that could not hold it all, however the planner split it, and the plan said it fit.
int8 now streams as nf4 does (`c4db4e1f`): the owned linears become `Linear8bitLt` on meta and each weight is quantised on its way to the card, by transformers' own step.
The same stage then peaked at 2.86 GB on node-a, and a streamed int8 model equals `from_pretrained`'s to the bit (`test_a_streamed_quantised_stage_is_from_pretrained_to_the_bit`, run on node-a's GPU).
It is released in 0.12.14 (2026-12-10); a pool still on 0.12.13 or older fails a split int8 job on any machine whose card cannot hold the whole model.

## A one-package repair broke the runtime it repaired (2026-11-07)

**After node-c's reboot its pilot agent added `datasets` to its runtime, and `import transformers` then failed: "huggingface-hub>=1.5.0,<2.0 is required".**
`add_datasets` installed `datasets==5.1.0` with its dependencies floating, and pip took `huggingface-hub` 2.4.0, which `datasets` accepts and `transformers` 5.8.1 does not.
The runtime passed nothing afterwards: `runtime_ready` imports transformers, so the next start would have rebuilt every gigabyte of it.
The S14 locks covered a fresh build but not the two repair paths (`add_cipher`, `add_datasets`).
Both now install the runtime's lock without torch's closure, PyPI only, hashes required and no dependencies resolved, so every package beside the one added is the locked version and torch is never touched.
Reproduced in a scratch runtime (hub 2.4 in, transformers broken; the repair set in, hub 1.33.0, `pip check` clean), and node-c's runtime was repaired with the same set.

## node-c's card needed a reset again, with nothing of ours on it (2026-11-07)

**At 13:39:32Z node-c's RTX 5070 took an Xid 175 (a 75 s timeout waiting on the GSP) and then an Xid 154, and `nvidia-smi` read "GPU requires reset".**
The process the driver named was a `python3` (pid 1844323) that was not ours: G6's last agent there had detached at 12:58:40Z, and no stage of ours ran on the card after.
So the fault is not something DSCP causes, and it will recur: it is the 2026-11-04 fault in the same VM, under another person's load.
What it would have cost a running job is what W28 and D26 already handle: the agent reads the driver's recovery action and steps aside (`gpu-unusable`), and a plan nobody trained on sleeps rather than fails.
Only a reboot of the VM clears it (`nvidia-smi -r` is not supported in the guest); the owner does that, since `sudo` there needs a password.

## A card that needed a reset held the week's job for a day (2026-11-04)

**At 04:55:14Z node-c's card took an Xid 154 ("GPU Recovery Action: Reset"), and the week's job lost the rest of the day and the next morning to it.**
The trainer hung inside CUDA right after outer sync 230 and could not be killed: at the evening stop the agent's SIGKILL left it alive, and systemd's own stop timed out with "Failed to kill control group".
The agent, blocked on that trainer's output, never asked for work again, while its heartbeats went on, so the coordinator read node-c as a working machine.
It admitted node-c as a new group at eleven boundaries in a row (05:09 to 07:49Z), none of them ever fetched, each costing the laptop one barrier deadline (up to 471 s): 420 steps in 2 h 43 min.
At 07:52 node-a yielded for its owner's use, the stall clock restarted the job onto node-c alone (`restarts` 1), and that plan was never fetched either: a plan nobody fetched has no clock, and the job sat `planned` for 8 h 17 min with node-a idle.
The next morning node-c's fresh trainer refused CUDA without saying so, the assignment was handed out 95 times in ten minutes, and the start clock failed the job at 01:28:34Z; the owner rebooted node-c and the job was revived at 5080 by hand.
`nvidia-smi -r` is not supported in the VM; only the reboot cleared the card.
The netns harness never met it: nothing there can make a process outlive SIGKILL, and a hidden card refuses at once rather than hanging.
Guarded by, on `claude/backlog-4`: the refusal sent as the machine's fault and a woken plan nobody trained on sleeping instead of failing (W28, D26, chaos scenario 10); the agent reading the driver's recovery action and stepping aside as `gpu-unusable`; a trainer that outlives SIGKILL marking the card unusable (W30); a machine that never asks for its stage held out of every plan (D27, `test_a_plan_a_machine_never_collects_does_not_wait_on_it_forever`); and a silent trainer told the pool went on without it (D28); chaos scenario 11 stops a trainer mid-run with SIGSTOP and expects the job to sleep and train again.
The week's result: `../spikes/PILOT_DRY_RUN_RESULTS.md`.

## The week's job rejected at the evening stop: an empty room read as a dead machine (2026-11-03)

**At 22:00 NPT the week's job `15955223842d` went from running to rejected at step 4479, with "nothing left that can hold this job: no peers offered", and the morning's starts had nothing to wake.**
The resume point frozen as it went is step 4460.
An outer step was open: node-c had uploaded its sync at step 223, and node-a's upload was still going over a link that had been failing for two minutes (the coordinator logged `pool-unreachable` for it).
`pilot_night.sh evening` stopped node-a first; it said "shutting down; telling the orchestrator" and then "could not say goodbye: detach failed".
node-c's goodbye arrived 14 s later, so its group was excused at once and node-a's group was all that was left.
The dispatcher spared node-a while the step was open, then condemned it once quiet past `BARRIER_QUIET_S` (90 s) and owed to the step.
`_room` declined to call the room empty, because a report had come inside the barrier's deadline, and the caller took that as a machine that died: the recovery planned onto a pool with nobody answering (`live: 0`) and rejected the job.
Two shields, one in the caller and one in `_room`, answered the same silence differently, and the D23 rule (the pool's absence is not a verdict on the job) fell between them.
The netns pilot never met it: there every machine's goodbye arrives.
Guarded by `test_a_room_that_empties_while_the_step_waits_on_a_silent_group_sleeps` (D24): with nobody in the pool answering, `_room` waits out the deadline and then puts the job to sleep.
On the owner's word the next morning: hotfix 0.12.9 (0.12.8 with D24 and an operator route, `POST /api/v1/jobs/{id}/revive`, that puts a job rejected for an empty pool back to sleep at its frozen resume point), validated, signed and installed on both machines; the job revived at 10:17 NPT and resumed from 4460 within two minutes.

## The verdict, read two days early: checkpoints left behind, and a row that could not tell (2026-11-03)

**Thursday's table, run on Tuesday evening against the live record, failed "nothing grows without bound".**
`pilot_verdict.py` read shards 0.35 GB at the end of the first day and 0.51 at the end, memory 101 MB and 130 MB.
Both halves of that were wrong in different ways.

**The shards were growing, for a reason.** tonibirat had five optimizer checkpoints on node-c (steps 1937, 2519, 2599, 3479, 3519) and an old adapter, where the store keeps two per machine and kind.
Four files had no row in `adapters`, 127 MB: the optimizer at 1937, 2519 and 2599 and the adapter at 2599.
All four the same way: at 08:46 UTC its group was excused while its trainer restarted for a rollback, and its checkpoint at 1937 then arrived over the relay, 36 MB read to the end and refused (`holds no stage`, 409), with the file left where it landed.
The 2519 optimizer had been recorded at 10:13; the group was dropped at 10:16:59, which removed the row and the file, and the resumed upload of the same file finished at 10:17:16 and was refused, putting it back with no row. 2599 followed at 10:22.
Every group excused mid-upload left one; the week excuses groups every evening and on every relay outage.
Now an upload from a machine with no stage is refused before its body is read, and one refused after it landed is deleted unless a row points at it (`Store.discard_unrecorded`; `test_a_checkpoint_from_a_machine_with_no_stage_is_refused_and_not_kept`, `test_a_checkpoint_whose_group_left_mid_upload_is_not_kept`, both failing without it).
The pool keeps 0.12.8 until Thursday, so its orphans keep landing; they are counted in the row, and each one is 18 or 36 MB named `<kind>-<node>-<step>.safetensors` with no row in `adapters`.

**The memory was not.** The first day was a night asleep (the job hibernated from its first evening until the third afternoon), so the reference was an idle coordinator at 101 MB; the end was one hourly sample that caught an outer step at 130 MB, with the process at 102 a minute later.
Now the row compares the median of the first quarter of the snapshots taken while the job trained with the median of the last quarter, and prints the peaks beside them; halves let a week-long climb from 80 to 120 MB through at 1.23 (`test_a_first_day_asleep_and_one_sample_on_an_outer_step_is_not_growth`, which the old row fails).

## A stage resumed at a point it had trained past (2026-10-29, read 2026-11-03)

**The pilot's rate job ended at step 260 of 200, and its record said so.**
Job `d864906461a3` (200 steps, two groups) admitted node-a's group at the boundary at step 20, and the group kept that step as its resume point.
node-a's trainer stopped twice mid-run (15:05 and 15:10 UTC) and was handed step 20 both times with the job past step 100; it trained from there, and its next hundred steps were dropped as resends (`progress events were not all applied`, about forty times).
The outer steps went on closing while node-a's steps went back, and node-c's group missed outer steps 9 and 10, most likely because by its own count it had reached the run's last step; it was dropped for missed syncs and admitted again at step 220, past the end, then at 260, one microbatch each.
The job closed with `steps_done=260`, and node-c's stage record reads step 260 with `steps` 1.
Not rare: the week's job holds step 1420 from its first night's wake, so any of its stages that died mid-run would have been handed 1420 with the job past 3300.
Now a stage that asks again at a resume point it has trained past resumes where its group can fetch, the last outer boundary, and only ever forwards; a wake or a re-plan starts every stage's record afresh and a rewind is served before the check, so neither is changed (`JobQueue.assignment_for`; `test_a_stage_rejoining_past_its_resume_point_resumes_at_the_last_sync`, for a group's point and for the job's).
And no group is admitted where the run ends (`try_admit_group`; `test_no_group_is_admitted_where_the_run_ends`).
All three tests fail without the change. The pool keeps 0.12.8 until Thursday.

## Four rollbacks for noise on the pilot's LoRA job (2026-11-03)

**The pilot's job rewound itself four times in 1,500 steps, and none of the four was a spike.**
Job `15955223842d` (LoRA on SmolLM2-1.7B) sat at a training loss near 0.005; the last stage's detector fired at steps 1950, 2297, 2900 and 2920 on losses of 0.065, 0.060, 0.025 and 0.085 against EMAs of 0.012, 0.020, 0.0045 and 0.021.
Each was three times its baseline, which is the whole of the rule, and none was a tenth of a nat above it.
Each cost the group a restart from its checkpoint and 200 steps of windows skipped; the pilot runs 0.12.7 and keeps doing it until the week ends.
Found while reading why both stages showed `ready` mid-afternoon.
Now a step must also be `MIN_RISE` (1 nat) above the EMA (`daemon/scheduler/spike.py`), which at pre-training's losses three times the EMA already is; `tests/unit/test_spike.py` holds the pilot's numbers.

**And each rollback ran seven times.** node-a's journal: after the rewind to 2920 its agent was told "rewinding to step 2920" again at 17:01, 17:04 and every two to three minutes, and after earlier spikes at 14:14 to 14:30 and 14:55 to 15:10, 18 rewinds for 4 spikes.
`restart_at` is derived from the stage's last step being past the resume point, and nothing moved that step back, so every relaunched trainer was stopped at its first report; its steps from 2920 to the old 2927 were dropped as resends.
Each spike cost about 15 to 20 minutes of node-a's card, and every rewind also restarted Adam from zero (`job ... has no optimizer checkpoint to resume from`), which is still open.
Now a stage handed its rewound start has its step set back to just before it, and the group's resume point is spent once every stage has it (`JobQueue._serve_rewind`; `test_a_rewound_stage_that_restarts_is_not_told_to_restart_again`, which fails without it).

## A cancelled job held the agent past its stop (2026-10-30)

**The short run's cancel at 16:34 stopped node-a's trainer at once, and its agent then spent two minutes uploading what the job no longer needed.**
`Checkpoints::finish` sent every held checkpoint and its Adam moments and waited for each: over Tailscale, the adapter at step 1639 and two optimiser files went on until the unit's stop at 16:35, and through it, until systemd killed the agent at 90 s (`State 'stop-sigterm' timed out`), so the pool never heard its goodbye.
Now a job the orchestrator calls cancelled or failed drops what it holds and does not wait on a send already started, and a machine that is going starts no new send and waits for the one in flight at most 20 s (`UPLOAD_GRACE`).
Guarded by `a_job_that_is_over_does_not_wait_for_its_checkpoints`, which holds an upload on a port that never answers: it waited until a 200 s timeout before the change and returns in 0.3 s after.

## A pool beside a pool, and a check that found itself (2026-10-14)

**node-a's unit named node-c by its office address** (`192.168.10.233:8010`), so away from the office it restarted every 30 s, 859 times before anyone looked.
node-c answers the same port over Tailscale from anywhere; the unit now names `100.110.244.74` in a drop-in.
An address that only works in one building is a defect in a unit for a laptop, whatever the laptop is doing that day.

**The week's pool runs beside the standing one, and `service install` would not put it there.**
It refuses a machine that already has `dscp-orchestrator.service` or a hand-made `dscp-worker.service`, which is the rule of one machine, one pool.
The pilot's units were written by hand under `dscp-pilot-*` names, with the text `service.rs` writes and a home each.
**Two workers on one machine share one block of ports**: the second to start logs `cannot listen on 47599 (Address already in use)` and runs on, unmeasured by its peers (`no path answered as that peer`).
With the standing workers stopped, each pilot worker answered on 47599 and measured the other, 0.5 and 0.2 MB/s over the relay.
The ports move only with the card's index (`CARD_STRIDE`), so two pools on one card cannot both be measured; the one that is to run a job has the port.

**`history_check.sh` reported a private key in history, and the key was its own source.**
It looked for the bytes `PRIVATE KEY-----` in every blob, and the script that says so is a blob since it was committed (`451e9c4`).
It passed on 2026-10-09 because it had not been committed when it ran.
It now looks for a whole PEM header, which its own text is not (`436d4a0`); 973 commits and 4419 objects, nothing found.

**Three manifests named no licence** (`dashboard/package.json`, `desktop/package.json`, `tauri.conf.json`), while the roadmap said every manifest did since 2026-10-01.
Nothing checked the claim; `audit.sh` does now (`3cc511c`).

**Read for Monday, the pilot pool showed two things the week would have.**
Its first nightly copy of the database was three files: SQLite's backup API carries WAL mode into the copy, the read-only `quick_check` cannot remove the `-wal` and `-shm` it opens, and pruning by `*.db` would have orphaned both every night.
The copy is now made a single file before it is checked, and pruning takes a copy's sidecars with it (`373e2bc`); node-c runs the 0.12.3 script until a release carries it, which costs 32 KB a night.
The runbook's submit command was `op.py POST /jobs`, which on a coordinator is the page and answers 404; every route is under `/api/v1`, and the steps for Monday are now in `design/PILOT.md` with that prefix.
`coordinator invite` printed one `--at`, the first network card's address: on node-c that is the office LAN, which a machine at home cannot reach, while the link itself carried all three. It now prints every address, the first as before.
**Every hourly snapshot of the pilot pool recorded the other pool's memory.** `pilot_snapshot.py` took the first process that looked like an orchestrator, and node-c runs two: it wrote 64 MB, the standing orchestrator's, while the pilot's coordinator held 88.
The week's "memory flat" row would have been judged on a process the week never touched. It now takes the orchestrator whose `--db` is in the data directory it was given; run on node-c from master it read 87 MB for the pilot and 64 for the standing pool. 0.12.3 still carries the old script.
On the way, five operator routes had `require_operator` above their docstrings, so the docstrings were dead strings and their OpenAPI descriptions empty (`12dc7d6`).

**The fuzzing entry points broke the desktop's clippy, and only the full run saw it.**
`desktop/src-tauri` compiles `worker/src/pin.rs` by path, and did not declare `cfg(fuzzing)`; `verify.sh --fast` skips the desktop stages (`966f09b`).

## v0.12.2 on two machines, and an agent that ended where it should have aligned (2026-10-13, night)

The scratch pool on node-c was upgraded from 0.12.1 to the signed v0.12.2 (`coordinator upgrade` with `DSCP_RELEASE_BASE=file://`, since the repository is private) and started again, with both agents idle in it.
**Both agents ended** with `This pool runs 0.12.2 and this machine runs 0.12.1` and aligned nothing.
The assignment poll runs every 5 s and the heartbeat every 30 s, so the poll is told first that the pool forgot the machine; it registered again, was answered 409, and returned that error out of the agent's loop.
Only the heartbeat's path and the start's path aligned.
Under a unit the restart aligns at start, which is why a service install heals; an agent started by hand stayed down.
Fixed in `412d029` (not in v0.12.2): the poll's path aligns as the start's does.
`test_align.sh` has the case now (14 checks): an agent in a pool that enforces nothing, the coordinator back on 9.9.9 with a database that does not know it; it failed with exactly the lines above before the fix.

Started again by hand, both 0.12.1 agents aligned at start and were registered on 0.12.2 in 63 s, the 10 MB binary over the relay included.
Job `cff4625eb02d` (SmolLM2-135M, two groups, one on each machine) then ran 26 outer syncs on the release binaries before it was cancelled.
node-a showed `draining` once: one heartbeat failed while a sync shard, the optimiser state and an adapter were all going up a 0.3 MB/s link, and the next one was answered.
That is the link full, not the thread: the job went on and no group was dropped.

## Two-machine checks after v0.12.1 (2026-10-12, night)

node-a and node-c over Tailscale, the scratch pool in `~/.dscp-office-pool` on node-c.
The link: 0.5 MB/s through the DERP relay in Bangalore, 127 ms round trip, no direct path.

- **P, live.** node-c's coordinator upgraded to v0.12.1; both agents started at 0.12.0 were turned away, aligned to 0.12.1 from the coordinator and registered again, without a hand.
- **A replica fetch stopped the heartbeat.** Job `ba7a8c293f56`: node-a's heartbeat thread also fetched the copy's files, one of 10 MB took minutes over the relay, the pool marked node-a draining and dropped its group, and its trainer ran on after the cancel because the agent heard nothing. **Fixed** in `d96527c`: the copy is kept on a thread of its own, woken by a heartbeat. `netns_pilot.py --takeover` 7/7, stand-in in 156 s.
- **node-a stood in.** Job `7763ee14ac9c`, node-c at Tier 2: the coordinator was stopped when both copies read the same `seq` in `data/replica/replica.json` (123). Elected 2 of 2 at term 8 after 139 s; both agents followed; outer sync 19 closed under node-a; `reclaim` took it back at term 9 with 22 files (114 MB); node-a followed back; 0 restarts.
- **A copy's files never finished over a slow link.** Files named by step (`adapter-<node>-<step>`) rotate faster than 0.5 MB/s fetches them, so a fetch answered 404 and the pass stopped there: every file after it went unfetched, `files.json` was never written, and parts of files no longer listed stayed. Codex's review raised the same window. **Fixed 2026-10-13** (`c22d60f`): a file that cannot be had is counted and passed over, and a part of a file no longer listed is removed. Live, job `f2d5476e4c12`: node-a held 6 of 7 files (the global weights, both groups' syncs, the dataset) where it had held none, heartbeats on time. What a stand-in may still lack is a group's newest per-step file, which the design already allows for (`API.md`, *A job in flight crosses a takeover*).
- **Q, split across two machines.** `DSCP_VRAM_LIMIT_GB=4` on both so SmolLM2-1.7B (5.03 GB to serve, batch 8, context 1024) needs two stages: layers 0-12 on node-c, 12-24 on node-a, sealed over the tunnel (jobs `129bbc840dfd`, `8b0fedcb17b8`). Serving needs Tier 1 on every stage. 64 tokens each, temperature 0, asked from node-c:
  - One client: first piece 1.3 to 2.7 s, 3.7 tokens a second by the wall clock. A token is about 220 ms, of which the relay's round trip is 127.
  - **Q3**, eight at once: 512 tokens in 21.2 s, 24.2 a second, **6.5 times** one client's; first pieces between 0.9 and 6.4 s.
  - **Q5**, adapter `5d21af8ea60c` (a LoRA job this pool trained on SmolLM2-1.7B, 30 steps) as `SmolLM2-1.7B:5d21af8ea60c`: the first request waited 94 s while node-a's stage fetched its 18 MB over the relay, then 4.3 tokens a second, and its text differs from the base's for the same prompt. Four base and four adapter conversations in one placement: 12.7 and 12.4 tokens a second.

## Two-machine takeover and reclaim (2026-10-12)

The Tailscale pool on node-a and node-c finished two-group LoRA job `9ef09441ac17` with no restart. A second job, `097ab05131ac`, was running at outer sync 2 when node-c's office coordinator stopped. Node-a's replica was at `[1,14]` while node-c's was at `[1,15]`; each first voted for itself, then both elected node-c's separate office agent at term 3. The job finished at outer step 9 with no restart. The maker stood aside on a plain start and reclaimed the stand-in's state and 12 job files at term 4.
Node-a's agent then stayed disconnected: the maker returned at the same TLS URL as the stand-in, but with the pool's key instead of the stand-in's key. `client::follow` compared only the URL, so its existing HTTP client kept the old pin. `pool::reachable` also left `pool.json` at term 3 after proving the maker at term 4. Restarting node-a's office agent restored contact, but this live run did not satisfy the no-restart reclaim check.
The worker now rebuilds its connection when either URL or TLS pin changes and saves a proved maker's newer term. The loopback reclaim test checks for a fresh follow event and the new term on disk, so an earlier log line cannot pass it.
Verified live the same evening on a release build of the fix: job `161009c55cda`, node-c's coordinator stopped at outer sync 37; elected 2 of 2 at term 6 after 313 s; `reclaim` took the pool back at term 7 with 23 files and `shards.before-reclaim/`; node-a's agent followed the maker in 20 s with the same pid and wrote term 7 to `pool.json`, and node-c's agent rejoined the same way; the job closed outer sync 39 and was cancelled, `restarts: 0`.
Both elections chose node-c's own agent, not node-a: a voter gives no ballot to a candidate whose copy of the pool's state is older than its own, and node-a's copy trailed by one to seventeen copies after a Tailscale dropout excused its group. So node-a standing in for node-c has still not happened; the rule worked as written.
Two more facts from the run: with node-c at tier 2 the planner still gave the job two groups, the second a volunteer's; and a job of two groups needs two Tier 1 machines when there is no volunteer (D16 limits groups to the anchors), which is why `9ef09441ac17` had node-c at tier 1.
The binary is a release build of `master`, not a release; v0.12.0 itself still has the bug.

## A stopped agent left pip downloading (2026-10-08)

Found in a scratch pool: an agent stopped with SIGTERM a minute after it joined, while it was building the coordinator's runtime ahead of need (`vote.rs`), and its `pip install` ran on with no parent, into a stage nothing would use.
A unit's stop or a Ctrl-C reaches every process of the group and never showed it; the desktop app stops its agent with a SIGTERM to that one process, which is how a laptop's agent is stopped.
Fixed on Linux: everything `pip_install` starts is asked to receive SIGTERM when the agent ends (`PR_SET_PDEATHSIG`, `dies_with_us`); macOS and Windows, which have no such call, still leave it.

## The desktop app could not read a sealed pool (2026-10-08)

Found reading the app's network code while putting it on `GET /events`.
An agent on a sealed pool publishes `https://host:port+1` as its `orchestrator`, and the app asked that address with a client that checks certificates against the web's authorities, which a pool's own Ed25519 certificate is not signed by: every page read and the stream failed the handshake.
With the agent stopped the app fell back to `bases[0]`, the plain port, which a pool that answers sealed should not be asked on.
Fixed: the app compiles the worker's `pin.rs` and `hashid.rs` as they are, the agent publishes the id of the key it pinned (`status.json` `pin`, a stand-in's own after D37), and the app asks over a client pinned to that, or to `pool.json`'s `pool_id` at `sealed[0]` when no agent runs, made again when the pin changes.
Checked against a coordinator started with `--tls-port` and a machine that joined it: workers and the event stream read through the pin with the agent running and stopped; another pool's id and an unpinned client are refused by a TLS server on the pool's own certificate (`desktop/src-tauri/src/agent.rs` tests).

## The dashboard's stream could not tell a dead coordinator from a quiet one (2026-10-08)

Found putting the dashboard's pages on `GET /events` instead of 26 SWR pollers.
Behind the dashboard's own proxy (a Next rewrite, as `docker compose up dashboard` runs it) a stopped coordinator left the browser's side of the stream open: curl stayed connected 12 s and more after the orchestrator was gone, and `EventSource` raised no error.
The keepalive every 15 s was an SSE comment, which `EventSource` never shows a page, so the page could not see the silence either.
And once it reconnected while the coordinator was down, the proxy answered 500, after which `EventSource` never tries again.
Fixed: the keepalive is a named `ping` event (a client with no listener drops it); the page treats 40 s without one as a dead stream, and closes and reopens one that died or was refused, every 5 s.
Measured in a browser: 0 requests to `/workers` and `/jobs` in 12 s with the stream open, polling back within the first 48 s of the coordinator stopping, the stream back and 2 requests in 20 s once it returned, and a newly registered machine on the page 0.6 s after it registered.

## A stand-in's coordinator outlived the pilot (2026-10-08)

Both `netns_pilot.py --takeover` runs after the lock fix passed every check and left the stand-in's Python coordinator running after the pilot exited, reparented to `systemd --user`, on the pool's port.
That is the design, not a fault: an agent stopped by hand leaves the coordinator it started serving the pool, so stopping one person's agent does not send every machine back to a vote (`test_coordinator.sh` holds it; a service unit stops both together).
A first fix stopped the coordinator with its agent and that check failed, so it was taken back; the pilot now stops what its machines left running when it ends (`stop_left_behind`).
The same day's week (`netns_pilot.py`, after the freeze change) passed all eleven checks, a hibernate and a wake each night through the new merge-after-the-pass path, and the takeover all seven (a stand-in in 157 s, training again in 309 s, no restart).

## A machine named its pool by address and was restarted every 30 s away from it (2026-10-08)

node-a at home, off the office network: its `dscp-worker` service names node-c's coordinator by address (`DSCP_ORCHESTRATOR`), the first register failed, the agent exited 1, and systemd restarted it every 30 s, 18 times in 9 minutes.
A machine that joined by a link already waited for its pool (`find_pool`); one named by address, which is how an imaged lab fleet is told, did not, so a lab machine that boots before its coordinator would do the same.
Fixed: an agent named its pool by address waits until something listens there, says `pool-unreachable` once (in `status.json`, so the desktop app shows it), clears it when it answers, and stops at once on SIGTERM.
Checked with the binary: alive and waiting at a closed port, exit 0 one second after SIGTERM, and on to registration once a listener came up.
node-a's own service runs an older binary and is the owner's; it waits only once upgraded.

## A freeze held the coordinator's lock for most of a minute (2026-10-07)

Found by reading, measured before fixing: `freeze_checkpoint` merged a job's shards inside the dispatcher's pass, which holds the one lock every heartbeat takes.
`merge_to` over 3 GB of shards took 10.4 s on node-a's NVMe, already the worker's 10 s heartbeat timeout.
A 1-2B job adds its optimiser moments, about four times the weights, so a hibernate or a recovery held the lock for about 50 s, and on a lab machine's slower disk past the 90 s after which the machines elect another coordinator.
Removing `@guarded` from the freeze would not have helped: `tick` holds the lock (an `RLock`) around the call.
Fixed: under the lock a freeze reads only the shards' headers (`merger.plan`) and hard-links the ones it chose into `shards/<job>/freezing/<time>/` with a `pending.json`.
`settle_freezes` merges them with the lock not held, after every pass and before `/resume` serves, one merge per job at a time; an orchestrator stopped in between merges at its next pass.
The finished artefact's download (`merge_artefact_to`) and a rollback's freeze moved out of the lock the same way.
`test_a_freeze_merges_with_the_lock_free_and_survives_its_shards_going` holds it.

## The takeover rehearsal (Sprint U, 2026-10-07)

`uv run scripts/ops/netns_pilot.py --takeover`: three machines in namespaces on node-a's one GPU, a pool made from the binary as a person makes it, a LoRA job of SmolLM2-135M in three groups, and the coordinator's machine (`c`) cut off in the middle of an interval.
Six runs; the sixth passed every check: a stand-in elected in 140 s, the job training again 284 s after the cut with no restart, `c`'s agent following the stand-in on its return and its coordinator standing aside (exit 3), and every machine paid.
Each of the first five stopped on something real:

- **The pilot's own addresses were wrong** (`.10`-`.12` for machines `netns_switch.build` puts at `.9`-`.11`), so it never saw the coordinator.
- **The machines never elected anybody.** Each stood, nobody saw another standing, and each voted for itself, one of three, term after term. The worker dialled a candidate only at the addresses its row lists as its interfaces, and a machine whose interfaces the worker does not tell apart (a veth here; anything it classes as skipped) lists none; the address the pool saw it at was in the row and never read. The coordinator's side (`election.moved_on`) already tried both. `Entry::places` now gives its interfaces and then that address, to the vote and to finding a stand-in alike; `vote.rs`'s split-vote test holds a machine reachable only that way.
- **The stand-in never let the old coordinator's machine go.** Its dispatcher condemns only a machine it has watched answer, and it never watched `c`, so every outer step was owed `c`'s group until the trainers gave up on it and trained on alone. A machine a job names that has not come back within 120 s of the dispatcher's first look now counts as quiet since that look (`ABSENT_AFTER_START_S`), which a plain restart needed too.
- **The stand-in waited for uploads nobody would send again.** Its copy said outer step 2 or 3; the machines were at 4, served the steps between by the coordinator that was gone, and an upload ahead of the coordinator's step is kept and never counted. A queue started from a copy (`started_from_copy`, at `took_over`) now catches up to the first upload past the step the copy held, before anything else has arrived (`outer step caught up`). The copy's own rows could not have said it: one made while a step was open holds uploads for that step.
- **A job's outer interval was lost at every restart, when the planner chose it.** `save_job`'s update left `sync_every` out and the planner sets it after the row is first written, so a restarted or taken-over coordinator refused every sync upload of such a job as one that does not sync. Found writing the test for the item above; the pilot sets the interval at submit, which is why it did not show there.
- **"Within one outer step" was the wrong measure of the copy.** A machine fetches the copy at each heartbeat, so it is up to 30 s and the copy's spacing behind; with outer steps 25 s apart here that is two steps. The check is now the step the pool was at 45 s before the cut.

Also: `worker released` was logged at every heartbeat, since a worker says it is not yielded each time; now only on a change.
Not done here: two real machines, and a job whose interval is minutes rather than seconds.

## A job in flight across a takeover, read before it was run (Sprint U, 2026-10-07)

An outside review of the code paths a takeover crosses, each claim checked here against the code before anything changed.
Real, and fixed:

- **A stage gave up its outer sync at the first error.** `carry_sync` returned when an upload or a poll failed, and the coordinator going is exactly that; the machines take a couple of minutes to choose another, and the trainer then waited out its own timeout for a file nothing was fetching. It now keeps trying until the step's deadline (480 s), and sends its file again whenever the process has followed the pool somewhere else (`client::moves`), since a stand-in started from a copy that may not hold it.
- **A row was counted as an arrived upload when its file was not there.** `sync_waiting_for` already read through the files, but the close decision counted rows, so a stand-in whose copy had the row and not the file closed the step and failed with `KeyError` at `_average_outer_step` (reproduced in `test_sync.py` before the fix). A row counts only with its file now, so that stage is waited for and sends it again.
- **`Store.snapshot` held the store's lock through `VACUUM` and `quick_check` on the copy.** Only the backup needs it; the rest runs on the copy alone.
- **A maker that found the pool moved on still said taking it back was not built.** It names `dscp coordinator reclaim`.
- **`reclaim` took the stand-in's database and none of its files.** `Store._rebase` would then point a row at the maker's own file of the same name, which can be its stale copy from before the outage, and resume a job from the past. The stand-in's files now come back with its state, listed and digested inside the sealed copy, and a job that is not over keeps the stand-in's files only (`reference/API.md`, *Taking the pool back*). Built the same day; `test_replica.py` and `test_coordinator.sh` show a stale file of the same name set aside.

Real, and planned rather than fixed today: a stage holding only leased spans of a corpus the stand-in does not have stops (U2). (A stand-in not asking whether a later term was chosen was built the same day.)
Checked and not so: that a stand-in serves with authentication off (its secrets come from `coordinator/secrets.json` through the environment, like any start); and that a machine that stood aside never stands again (it does, once nobody it can dial is standing). A term that rises every few minutes in a minority is the vote working: one ballot a term means a split vote settles only at a new term.

## The pool taken back, and a stop that never said why (Sprint U, 2026-10-07)

`tests/integration/test_coordinator.sh`, 63 checks: with a stand-in coordinating at term 2, `dscp coordinator reclaim` on the machine that made the pool fetches the stand-in's database sealed to the pool's key, the stand-in stops and sets its claim aside, and the maker serves on the pool's key at term 3.

- **The first run left the stand-in coordinating.** It was told to stop by `signal.raise_signal(SIGTERM)`, and uvicorn 0.54 raises a signal it caught again once it has stopped serving, so the process ended before it set its claim aside; its agent saw a claim and started it again at term 2. The same call was in the maker's every-minute check from earlier the same day, where it would have ended the process without saying why; no test reached it. Both now set `should_exit` on the servers.
- **And the maker bound the port before the stand-in let go of it.** A reclaiming maker now waits up to a minute for it.
- **Not fetched**: the files the stand-in's rows name. A resume point written during the outage is in the database the maker takes and not on its disk.

## The machine that made the pool comes back to one that moved on (Sprint U, 2026-10-07)

`tests/integration/test_coordinator.sh`, 62 checks: with the elected stand-in coordinating at term 2, the original coordinator is started again. It asks the pool's machines, says "coordinated at ... since term 2, chosen by 1 of 1 of its machines", and exits with status 3 without serving.

- **The first run started it anyway**, into "address already in use": it asked only the machines its last saved roster said may coordinate, and that roster was saved seconds after the machine's agent restarted, when its row carried no word yet. The same thirty seconds that cost the agent its right to stand two days before. Every machine of the roster is asked now; the word that counts is the one in the claim.
- **Not built**: moving the pool back. The machine that holds the pool's key coordinates nothing after a vote until it is.

## The elected machine coordinates with nobody at it (Sprint U, 2026-10-07)

`tests/integration/test_coordinator.sh`, from the binary, on loopback: the coordinator is stopped for good with the joined machine's agent running. The agent stands at 90 s, refuses a ballot nobody signed, elects itself at 120 s as the whole roster, takes the pool over and starts the coordinator on the pool's port, which answers as the pool at term 2. Nobody runs `takeover`.

- **Not run**: more than one real machine. The worker's tests have four machines in one process on loopback addresses, where the best candidate is reached by half, stands aside after its minute, and the second is elected by all four at the next term.
- **The same agent then follows the coordinator it started**, with no restart: it finds the claim on its own address, counts it, moves every client in the process to the sealed port on the key the claim names, and registers again by its own key (61 checks).
- **Left as it is, and known**: stopped by hand, the agent leaves that coordinator running. A job in flight across the move has not been run.

## A machine left alone stands and votes, and the first run found a restart had taken its right to (Sprint U, 2026-10-05)

`tests/integration/test_coordinator.sh`, from the binary, on loopback: the coordinator is stopped for good with the joined machine's agent running and nobody tells it anything. After three heartbeats unanswered it answers on the pool's port as a candidate, after a fourth it gives itself its one ballot, and as the whole roster that is a majority; `dscp coordinator takeover` then starts on the claim the vote made, on the port the candidate gives up.

- **The first run elected nobody**: the agent had been restarted seconds before the coordinator went, and "the pool never said this machine may coordinate it". At its start an agent fetched the roster before its first heartbeat, in which it has reported no free space and so holds no word from the pool, and wrote that over the good roster it held from before the restart. A coordinator lost in the thirty seconds after any agent's restart took that machine's right to stand with it. A roster already held is now left alone until the first heartbeat.
- **Not run**: more than one real machine (three voters in one process is what the worker's tests have); two candidates each short of a majority; an agent started while the pool is silent, which stops instead of voting.

## A machine takes its pool over, and the first run found it held no word to do it with (Sprint U, 2026-10-05)

`tests/integration/test_coordinator.sh`, from the binary, on loopback: the coordinator is stopped for good, `dscp coordinator takeover` is run in the home of the machine that joined, and that machine answers as the pool on the pool's port at term 2, on its own key, with a claim (the pool's word, the roster the pool signed, its own ballot) that the same machine's agent counts before it follows. 59 checks.

- **The first run refused the takeover**: "the pool never said this machine may coordinate it". The roster the machine held was the one it fetched with its first copy, before its first heartbeat, and in that roster it holds no copy and has reported no free space, so the pool gave it no word. An agent fetched the roster again only when the database changed, which on a quiet pool is never. It also meant the seven-day word was never renewed on a quiet pool. The roster is kept at every heartbeat now.
- **Not run**: two real machines; a job in flight across the takeover; the machine that made the pool returning; a takeover with no network to build the coordinator's Python environment with.

## The data plane sealed: a tap on the cable reads nothing (Sprint T, 2026-10-05)

Built the same day it was measured (the entry below), and run on node-a's card through `netns_pair.py --scenario pipeline`, two machines made of network namespaces with a cable and a LAN between them.

- **Twelve checks, all passing**: a two-stage pre-train (`571e0c95d7e6`), a LoRA fine-tune (`71b4097d80a1`), the pre-train again with int8 boundaries (`74d4311be496`), split inference (`451515ccca59`) whose text matches the model on one process, and a fine-tune after the cable was pulled (`064ac85467dc`). Every link of every job reported `sealed`, and the orchestrator recorded the same on each boundary.
- **A tap on the cable** (a raw socket on the wired interface, recording every frame during the inference job) saw the stages' greeting and could not find `"op"`, which is in every message one decoding stage sends the next.
- **The same run with `DSCP_SEAL=0` fails exactly those two checks** and passes the other ten, so the tap is a check that can fail.
- **Three machines on a shaped gigabit switch with peer sync** (`netns_switch.py --train --arms auto`, job `5cc09a5683e6`): two peer steps on each worker, none fell back, with every file between groups sealed in `peer.rs`.

What it costs, on this machine:

| | in the clear | sealed |
|---|---|---|
| One inference hop through `Channel`, p50 (`bench_wire.py`, loopback) | 225 to 259 us | 240 to 265 us |
| Bulk, 4.19 MB frames | 1700 to 1740 MB/s | 600 to 640 MB/s |
| Bulk, 33.5 MB frames | 1240 to 1740 MB/s | 690 to 790 MB/s |
| A peer exchange of 60 MB shards among three, release builds, two runs each | 4.7 to 9.0 s | 4.9 to 6.9 s |

- **A hop does not show it**: the difference is inside what two runs of the same thing differ by.
- **Bulk falls to about 40% on loopback**, which is five to six times what a gigabit cable carries (125 MB/s) and twice a 2.5 gigabit one. The cipher alone measured 2283 to 2645 MB/s; the rest is the two copies a sealed frame makes where a clear one is sent as views of the tensors and read into the buffer the decoder hands out. On 10 gigabit the seal would be what a frame waits for, and nothing here has such a link.
- **The peer exchange does not show it either**: the spread between two runs of one build (51 to 79 s of wall clock) is larger than any difference between the builds. A debug build looked a third slower sealed, and that was the debug build.
- **node-a's runtime was topped up in place** by `dscp provision`: three wheels, 5 MB, no rebuild.

Not done: a capture between two real machines, a machine without AES or wide vector instructions, and a same-seed loss comparison (the seal changes no byte a stage computes on, and the from-pretrained artefact and the inference text above are the evidence that it does not).

## Sealing a frame costs a twentieth of a gigabit link (Sprint T, 2026-10-05)

Measured before the data plane's encryption is built, to decide whether it is the default (`scripts/ops/bench_seal.py`, one core of node-a's Ryzen 5 6600H, which has AES-NI).

| Frame | CRC-32, paid today | ChaCha20-Poly1305 | AES-256-GCM |
|---|---|---|---|
| 4 KiB, one hop at inference | 3420 MB/s, 1.2 us | 1790 MB/s, 2.3 us | 2327 MB/s, 1.8 us |
| 4 MiB, a training activation | 4404 MB/s | 2645 MB/s | 4720 MB/s |
| 64 MiB, an adapter | 4316 MB/s | 2283 MB/s | 3573 MB/s |

- **Both are 14 to 38 times what a gigabit cable carries** (125 MB/s), sealing and opening alike, so on a cable or on Wi-Fi the cipher is not what a frame waits for.
- **A decoded token pays about 5 us more a hop** (seal and open of 4 KiB), against the 18 to 25 ms a token costs on this card (Q6).
- **So it can be the default**, by the rule ZERO_SETUP 4.15 set and D32 followed.
- **ChaCha20-Poly1305 is the one to use**: half of AES-GCM's speed here, and it does not lean on the processor having AES instructions, which a pool of mixed laptops cannot promise and this machine could not be made to lack.
- Not measured: a machine without AES-NI, a 2.5 or 10 gigabit link (at 10 gigabit ChaCha20 on one core is about the link's speed, and it would be an option there, not a default), and the cost of the copy a sealed frame needs where today's frame is sent as views of the tensors.
- **What it needs that is not there**: the trainer's runtime has no AEAD (`cryptography` is in the coordinator's runtime only, and Python 3.12's `ssl` has no pre-shared keys), so building it adds a package to every machine's runtime, and the peer-to-peer sync path in `worker/src/peer.rs` needs the same seal in Rust.

## A machine behind a firewall says so, and dials (Sprint O, 2026-10-04)

`scripts/ops/netns_pair.py --scenario reach`: two machines made of network namespaces, a coordinator on their LAN, the real agents and trainers on node-a's card, and a real firewall (`nft`, which works in an unprivileged namespace).
With both open, each agent was dialled back on 47599 and 47600 and a two-stage pre-train (`9a09cecac2b2`) ran with machine A as the listening end.
A was then given a rule dropping incoming TCP 47599 to 47620 and restarted: it said `port-closed` ("The pool could not open a connection to this machine on port 47599 and 47600 ...") with `sudo ufw allow 47599:47620/tcp`, the pool showed the same sentence and `dialable: false`, and the same job (`1b2593a05d9a`) finished with A dialling and B listening.
The rule removed and A restarted, the problem went from the machine and the pool.
Nine checks, all passing.
The coordinator dials only the address the request came from, so a machine with several interfaces is tested on the one it reaches the coordinator by, not on each; and the command is chosen by what is installed (`ufw` enabled, `firewalld` running), not by which firewall actually dropped the connection.

## A machine holds the windows it is leased, not the corpus (N6, 2026-10-04)

node-a alone: a coordinator from the checkout and two workers of the release build with their own homes on one card, a two-group SmolLM2-135M pre-train, 60 steps, `sync_every: 10`, holdout 0.1 (job `beca3b0337f5`).
The coordinator built the corpus (240,666 bytes, 235 windows); each worker fetched **41,104 bytes of leased windows at a time**, six spans over the run, and held no corpus and no dataset at any point.
Before, each fetched the 428,592-byte dataset and the whole corpus.
The leases were `[0,20) [20,40) [40,60) ... [212,235)` and then `[0,20)` of epoch 1: contiguous, none twice, none missed.
A stage that reads spans reads exactly what it would have read from the file (`tests/unit/test_trainer.py`, the same batches through a lease, past it into the next pass, and after a renewal).
Not run: a group lost mid-run with spans (the ledger's reclaim is tested, a lost group reading spans is not), two machines, and a corpus large enough for the saving to matter.

## Two uploads that landed together stopped a job (2026-10-04)

Found by the first N6 run and not caused by it: both workers' sync shards arrived within a second, both requests passed "this outer step can close" and both started averaging.
The commit was already a compare-and-set, but the files were not: the winner moved the shards and the output while the loser was reading them, the loser fell to the in-memory route, and that route cannot read an int8 shard (the default since D34).
The second worker was answered `409 cannot average I8`, logged `sync 0 not sent`, never fetched the result, and the job stood at step 10 until it was cancelled.
One card with two workers makes the uploads simultaneous; two machines of the same speed would too.
Now one caller averages a step at a time (`JobQueue.claim_close`), and the other is told the step is not closed yet, which is what a group that arrives early is always told, and fetches the result when it is there.
**v0.11.0 carries the defect** (as 0.10.x did): its coordinator can stall a job whose groups upload in the same second.

## The installer chooses the root (2026-10-04)

`scripts/install.sh` gives a machine with no `~/.dscp` its root: asked at a terminal, and otherwise the internal disk with the most free room, never a USB disk and never one that cannot hold a link.
On node-a the candidates it finds are the home disk (5.4 GB free), `New Volume` (16.3 GB) and the Windows partition (19.5 GB); the external exFAT drive is left out twice over.
So with nobody to ask, an install on a machine like node-a would choose the Windows partition: the roomiest is not always the one a person would pick, which is why a terminal is asked.
`tests/integration/test_install.sh` hands the disks in (`DSCP_ROOTS`), so the rehearsal writes to none of this machine's.

## One sentence for a problem, on the command, the app and the page (Sprint O, 2026-10-04)

A worker whose home was on a 3.3 GB filesystem, a coordinator from the checkout, the page and the app's page in headless Chromium.
`dscp status`, `status.json`, `GET /api/v1/workers` and both pages gave one sentence and one remedy for `disk-low`, because there is one file they all come from (`daemon/problems.json`).
With the release binary (`tests/integration/test_coordinator.sh`, 44 checks): the coordinator stopped, the agent said `pool-unreachable` within a heartbeat and `dscp status` printed it; the coordinator back, the list was empty on the machine and on the pool.
The coordinator keeps a worker's sentence (it holds the numbers) but only under a code the catalogue has, takes the kind from the catalogue, and bounds the text: it ends up on a page.
`status.json` keeps `problem` as one string beside the list, so the app already installed still shows something.
What this does not do yet: a machine the pool refuses never registers, so its problem is on its own screen and not on the owner's.
The app was checked through its development bridge in a browser, not in the packaged window.

## Another version is refused at the door (Sprint P, 2026-10-04)

The frame header has no version, so two releases in one pool fail as `FrameTooLarge` in the middle of a job.
A worker now says its version at registration and the binary's coordinator, which is told its own when it is started, answers another with 409, both versions and the command.
Checked with the release binary on node-a (`tests/integration/test_coordinator.sh`, 42 checks): its own agent joins and the pool shows `0.10.1`; a registration that says `0.0.1` is refused and is not in the pool.
A worker from before this says nothing, and is refused the same way, so the first release that carries this is one every machine in a pool takes together.
A coordinator from a checkout has no release to name and enforces nothing, which is what every harness in `scripts/ops/` runs.
Not built: the worker aligning itself. Until then the sentence in `status.json` is the whole remedy, and a person runs it.

## One storage report, three places to read it (N7, 2026-10-04)

A worker with its own home on node-a, a coordinator from the checkout, the web page and the app's page in headless Chromium.
`dscp storage`, `status.json` and `GET /api/v1/workers` gave the same bytes for every folder (models 272,437,483), and the card on both pages printed what the command prints: 272 MB, 17.2 GB free.
The page's copy has no root: a path can carry a person's name, and the page is read by more people than the machine's owner. The app's has it, from the status file on its own disk.
The coordinator keeps only the fields it knows from what a worker sends, as the types they should be, and at most 32 folders, since it ends up displayed.
The app was checked through its development bridge in a browser, not in the packaged window.

## A draft model would not pay on this card (Q6, 2026-10-04)

Measured before building it, one conversation with a cache, bfloat16 on node-a's RTX 3060:

| model | layers | a token | a pass over five positions |
|---|---|---|---|
| SmolLM2-135M | 30 | 22.5 ms | 30.1 ms |
| SmolLM2-360M | 32 | 25.2 ms | 32.5 ms |
| SmolLM2-1.7B | 24 | 18.6 ms | 24.0 ms |

At one conversation a token's cost follows the number of layers, not the number of parameters: the card is waiting on the host to launch each layer, and the smallest model has nearly the most layers.
Speculative decoding spends four draft tokens to save up to four target passes, so with a draft that costs what the target does it is slower at any acceptance rate.
It pays where a target pass is several times a draft token: a 7B target or larger, or a real network hop under every target pass and none under the draft's.
The half it needs from the cache is there and tested (`test_a_length_can_move_back`): a pass names the position it writes, so rejected guesses are simply written over.
What a pass over five positions costs, 1.3 times one, is the other number it will need.

## An adapter the pool trained, answering beside the base (Q5, 2026-10-04)

On node-a, two workers on one card, one coordinator.
LoRA job `a82702c11f76`: 150 steps over SmolLM2-360M-Instruct, two stages, on 600 lines saying the pool's mascot is a purple heron named Quillon.
Then serving job `e8c7116c0ba3`: the same base, eight rows, cut at layer 18.
- `/v1/models` listed `SmolLM2-360M-Instruct` and `SmolLM2-360M-Instruct:a82702c11f76`.
- The base, asked for the mascot: 'a playful and charismatic character named "Dancey."'
- The same question to `...:a82702c11f76`: "The mascot of the DSCP pool is a purple heron named Quillon."
  **The same text** as the base with the adapter merged into its weights gives on one process (224 projections merged, greedy).
- Each stage fetched the adapter once, 8.7 MB, and took its own layers: 126 projections on 0-18, 98 on 18-32.
- Eight at once, four through the adapter and four without: the four adapter rows gave the adapter's answer exactly.
  The four base rows gave three different invented names ("Dancey", "Dragon", "DSCP Dash"): bfloat16 in a different batch shape again, on a token the base has no opinion about, not the adapter leaking between rows (float32 on the test models is exact for mixed rows, `tests/unit/test_attach.py`).
- The chat page, in headless Chromium against the served model, dark, light and at 390 px: the model is listed, an answer streams, Stop ends it on the stage (`finish: cancelled` after 35 tokens), and a key that is not one says so.

**Not shown:** two real machines, an adapter for a quantised (nf4) base, more adapters than a stage keeps.

## A ninth client beside one person's script (Q4, 2026-10-04)

Job `7a76e6cde811` on node-a, the Q3 placement: eight rows, SmolLM2-360M-Instruct on two workers.
- One key sent 16 requests of 160 tokens at once; a second key asked one second later.
  The second key's first piece came at 5.5 s, when the first row came free, and its answer was done at 6.9 s; the script's own second eight finished at 12.0 s, which is when first come first served would have started it.
- The script's key revoked 1.5 s into an answer: the stream ended there with "this key was revoked", the stage stopped, and the next request with the key was 401.
  The 49 pieces it had been sent were still counted against it.
- A key with 120 tokens a day: 95, then 60 with `max_tokens` cut to the 25 left, then 429 `insufficient_quota`.
  The second request passed the limit by its own 35-token prompt, which is not counted until it has been read.
- From the binary, in an empty home (`tests/integration/test_coordinator.sh`): `coordinator key add` makes a key that opens `/v1` and no operator route, is in neither the database nor the log, and is refused once revoked.

## Eight clients on one split model (Q3, 2026-10-04)

Job `32870b501c82` on node-a: SmolLM2-360M-Instruct, `batch` 8 and `seq_len` 1024, layers 0-18 and 18-32 on two workers sharing one card, 160 tokens each through the `openai` package.
- One client alone: 31.4 tokens a second.
- Eight at once: 1,280 tokens in 5.98 s, 213.9 a second, **6.8 times** one client's; every client's first piece inside 0.52 s, one request admitted a pass.
- Twelve on eight rows, sampling at 0.8 and 0.95: all answered in 12.1 s, the last four waiting for a row.
- Per pass on the first stage: 16.3 ms of compute and 14.2 ms of waiting alone, 17.7 and 16.2 with eight rows. The batch is close to free, which is also why cohorts were not built.

**The time account found the one thing that was not free.**
With eight conversations sampling, the first stage's wait went from 15 ms to 52 ms a pass and each conversation from 30 tokens a second to 14.
The last stage sorted the whole vocabulary on the CPU for every row to cut the nucleus: 4.6 ms a row.
**Fixed** (`daemon/models/generate.py`, `sample`): sorted on the card, and only the nucleus copied out for the seeded draw. The wait is 18.8 ms with eight sampling, and twelve clients took 12.1 s where they had taken 20.1.

**The planner charged a generation job `batch` whole sequences** of activations and logits, where a pass is one prompt or one token each: eight conversations at Qwen2.5-7B asked 30.8 GB of a stage.
It now charges one sequence and `batch` key-value caches, which is what is allocated.

One of two greedy answers decoded beside seven others parted from the answer it gave alone, 615 characters into 762: bfloat16 in a different batch shape, not a wrong cache (float32 on the test models is identical).
**Not shown:** two real machines, a model at 7B, a long prompt admitted while others are talking (they wait one pass for it).

## A split model answered an OpenAI client (Q2, 2026-10-04)

Job `8feb146287fc` on node-a: SmolLM2-360M-Instruct served by two workers on one card, layers 0-21 and 21-32, a coordinator from the checkout, and the `openai` Python package pointed at it with nothing changed but the base URL.
- Streamed: "The capital of France is Paris." in seven pieces, a median 26 ms apart; the same request unstreamed gave the same text.
- First piece after 1.35 s on the first request (the card's first pass), about 30 ms on every later one; 32 to 40 tokens a second.
- `stop`, `max_tokens`, a repeated `seed`, a 1,531-token prompt against a 1,024 context (400) and an unknown model (404) each did what an OpenAI server does.
- A client that hung up eight chunks into a 400-token answer: the stage ended it as `cancelled` after nine tokens.
- 170 s with nobody asking, past the 120 s stall clock: still `running`, and the next request was answered.
- Cancelled: both trainers stopped on their supervisors' next report, nothing left on the card.

Per token on the first stage: 16 ms of its own compute, 10 to 15 ms waiting for the second stage, the codec and the wire a tenth of a millisecond between them.
**Not shown:** two real machines (the wait then carries a real link), more than one client at a time (they queue until Q3), a coordinator run from the binary, and authentication on.
The base SmolLM2 models have no chat template; a served base model is prompted with a plain transcript and continues it rather than answering.

## Data path (D21)
The corpus is a file, not a list. `daemon/data/prepare.py` tokenises once into a cached
`daemon/data/store.py` corpus keyed by a hash of (spec, tokeniser identity, vocab, width);
`training_batches` opens it and reads windows by arithmetic. Measured 0.18 bytes/token resident
against 16.1 for `list[Window]`.

A stage gets a **contiguous span of positions** in a global order that is a pure function of
`(window count, seed, epoch)` - `daemon/data/schedule.py:permute`, a Feistel network, never
materialised. **There is no group count to pass it, and that is the point.** `corpus.shard()`'s
`windows[g::G]` made the mapping a function of `G` and silently re-served 379 windows and skipped 45
going from `G=2` to `G=3`; `order`, `shard` and `split_holdout` are superseded and kept only so
`tests/unit/test_schedule.py` can pin that failure against the replacement. Do not add callers.

Held-out windows are chosen by **window id**, not contents, so every group evaluates on the same
ones. A content hash also cannot split a repeated document, and repetition is what a corpus has.


## Building a corpus (D21 step 1)

`prepare()` writes the corpus **streaming** - measured 2.4 MB peak for 4M tokens and 2.4 MB for
100M, against the 33.9 bytes/token the old build path held. It runs on the worker, so the build
cost was the ceiling on how much data a run could have, not the disk.

`cache_key` hashes the tokeniser's **`get_vocab()`**, not its `name_or_path`. That is what makes
the name portable: **build a corpus once with `scripts/ops/ingest.py` and copy the `.bin` into
another node's `datasets/corpora/`, and it is a cache hit there.** Neither GPU node has the
`datasets` package, so that copy is how a streamed Hugging Face corpus reaches them at all.
`BUILD` is in the key; bump it when the bytes change for unchanged inputs.

A corpus is keyed by `seq_len + 1`, so one built for `seq_len: 1024` is not reused at 2048.

**A recorded cache key is not a recoverable corpus.** `docs/RESUME.md` records the 127M-token
FineWeb-Edu corpus as `318eaf495654bdcf9c54528cfbc06988` and does *not* record the submit body that
produced it. Rebuilding from the spec that document describes produces
`08bfce3335cc8d4ae4d9cb784b8fe303` - and the two files are **byte-identical**, checked with `cmp`.
So the 254 MB on disk was a corpus no job could ever hit again, and the promise that a `.bin` copied
between nodes is a cache hit there holds only if the *spec* travels with it.
Record the dataset block, not the digest.

`pack` **tiles** (`ids[:width]`, `ids[width:]`); windows overlap by one only when they are *read*.
Flattening pack's output with `[:stride]` discarded one token in every `width`, which is what
`BUILD = 2` marks.


## Full-weight training (D21 step 2)
`--mode pretrain` trains the stage's own blocks instead of adapters over a frozen base;
`unfreeze_stage` unfreezes **only this stage's layers**, because every stage holds the whole model
object and unfreezing the embedding/head everywhere would put one tensor in several shards, which
`daemon/models/merger.py` refuses. Only the first/last stage writes embedding/head.
`--optimizer adamw8bit` is 2 bytes per parameter of moments against 8 - the difference between a 2B
run fitting the pool and not - and is **refused, never silently downgraded**, because a run that
asked for it and got 32-bit OOMs minutes later on another machine.
`--mode pretrain` refuses a quantised base: a quantised weight has no gradient to take.

`merger.py` streams (peak memory is one 8 MB buffer, not one model) and refuses a missing layer, an
overlap, or a truncated shard - each of which otherwise produces a file that *loads*.


## Loss-spike rollback (D21 step 3)
`daemon/scheduler/spike.py` is the rule, run on both sides so worker and orchestrator agree:
non-finite fires at any step with no warmup (a NaN is the absence of a number and propagates to
every gradient it touches); a finite loss fires at 3x the EMA after 50 steps of warmup, because
from-scratch loss falls from `ln(vocab)` steeply and a ratio test there fires on ordinary progress.
**A spiking step is never folded into the EMA** - letting it in raises the baseline by ~alpha*threshold
and a diverging run walks its own detector upward until nothing fires.

The trainer **skips the optimiser step on a non-finite loss** (no later rollback can undo NaN
weights) and reports; the orchestrator decides. `loss` crosses the wire as `null` for non-finite,
because `json.dumps(nan)` writes a bare NaN token a strict parser refuses - losing the whole batch
including the report of what went wrong.

`JobQueue.rollback_spiked_groups` rewinds **per group** to the last checkpoint and sets
`group_skip`, which reaches the worker as `--skip-steps`. `Dispatcher.tick` calls it before the
failure paths, because a spike is the one condition where nothing is broken. The stage is told to
restart via `restart_at` on the **progress response** - not the assignment - because a training
stage polls for nothing: its supervisor is blocked reading stdout. That is the same channel
`cancel` uses, and the reason is the same. `restart_at` is derived, not stored, so it clears itself
when the group reports from the step it was rewound to.
`--init random` builds from `config.json` with no trained weights, skips the streaming loader
(there is no checkpoint to stream), and is refused without `--mode pretrain`. The watermark is `group_spiked_at`, not
`group_resume`: rewinding to step 20 does not make a spike at step 44 history, and using the resume
point makes a job rewind to the same place forever. Refuses with no checkpoint (rewinding to -1 is
restarting the run, not a rollback) and caps at `MAX_ROLLBACKS`.


## A job field has to cross five boundaries (learned the hard way)

`SubmitBody` -> `JobQueue.submit` -> `Job` -> sqlite (column + migration + upsert + restore) ->
`Assignment` -> **the assignment JSON** -> the Rust `Assignment` -> the trainer's command line.
Miss the JSON and the Rust struct's `#[serde(default)]` silently supplies a plausible wrong
answer. That is how `mode`/`init`/`optimizer` and `sync_every` each sat on both sides of the wire
while no job could pretrain and **DiLoCo had never once run** - the orchestrator reported
`sync.enabled: true, every: 20` the whole time, which is what made it look wired.
`tests/integration/test_orchestrator_api.py` asserts the assignment reply carries them; a new
field needs the same.


## D21 limits that are real, not oversights

- **A full-weight shard exceeds `MAX_ADAPTER_BYTES` (256 MB) by construction.** 135M params at
  float32 is 538 MB, and the same cap governs the DiLoCo sync upload. It is not an arbitrary
  number: `_read_capped` buffers into memory and node-c has 7 GB of RAM. Fixing it means
  streaming to disk, which changes the endpoint's contract. Until then a pre-training job larger
  than ~65M parameters cannot checkpoint or sync.
- **`profiler` has no full-weight term.** It sized the live 135M run at 1.60 GB against a measured
  2.25 GB, 29% under. Harmless there, not at 1-2B.
- `save_weights` writes float32 whatever the run trains in, which doubles a bf16 checkpoint.


## What a live multi-group run cost, and what now guards it

- **`diloco.apply` must never run under the shared lock.** 13.7 s measured for a 33.4M model
  across three groups, linear in parameters. Heartbeats are metronome-regular, so the phi-accrual
  detector reads a 14 s stall as every machine dying at once; recovery then re-plans against an
  empty registry and rejects a healthy job. `accept_sync` is a **module-level function** for this
  reason - every `JobQueue` method takes the lock, so the expensive half cannot live on the class.
- **A `Default` impl is as dangerous as `#[serde(default)]`.** `Reply` derived it, giving
  `restart_at: 0` where the "not rewound" sentinel is `-1`, and `flush` returns that default on
  any failed progress POST. One dropped report rewound a run to step 0.
- **`_positional` is exhaustive on purpose.** Every parameter outside a decoder block belongs to
  one end - embedding side if named like one, head side otherwise. The old positive-match list
  silently dropped `model.norm`, which then loaded from the artefact at its `1.0` init.
  `test_a_from_scratch_artefact_holds_every_parameter` asserts the written set equals
  `named_parameters()`, so a new architecture is covered without anyone remembering.
- **A pre-training stage resumes through `load_weights`, not `load_adapter`.** The resume was
  gated on `not pretrain`, so recovery, rollback and replacement each rebuilt the model untrained
  while reporting from `--start-step`.


## Where a whole model may not be held (the streaming rule)

The orchestrator is node-c: **7 GB of RAM behind a 12 GB card**. Every path that once held a
whole model now streams, and each was found by a live run rather than by a test:

- both uploads stream to disk (`_stream_to_file`), and the row keeps a path
- `diloco.apply_to` chunks **inside** a tensor - per-tensor is not enough, 135M's embedding alone
  is 679 MB of working copies at G=3. `apply` measures **9.1x the model**.
- global weights, momentum and the frozen resume point are files, not SQLite rows
- `merger.merge_to` for the artefact and the checkpoint freeze; `FileResponse` for both downloads

**`_stream_outer_step` locates its inputs by path, so an ingress left un-streamed silently
disables all of it.** That happened: `upload_sync` was missed for an hour, every outer step took
the in-memory route, and the only symptom was the orchestrator at 4.45 GB of RSS until
phi-accrual declared the whole pool dead. The fallback logs which shards are not files now.

**`adapter_shards()` returns models. Call it only where models are used.** Four callers wanted
*facts* about the shards - who has arrived, which groups are complete, what step they are for -
and got every byte. The worst was `sync_open`, the stall-clock check: it asked "is anyone waiting
at the barrier?" by loading three 269 MB shards, and the dispatcher asks that **every tick**. On
the live 135M run that was 807 MB allocated and discarded every ten seconds for a boolean, and it
rejected a healthy job at outer step 2 while the averaging beside it was streaming correctly.
Ask `adapter_meta` (names, steps, sizes) unless the weights themselves are the answer.

**Test these through the endpoint.** The unit test for streamed averaging pre-wrote its shards via
`store.put_adapter(path=...)` and passed while every real upload buffered. A test that constructs
the state it wants to observe proves nothing about the path that normally produces it.

`MAX_ADAPTER_BYTES` is 1 GB, sized by what is left: `download_sync` still slices the global
weights in memory, which is one model.


## Live-hardware facts no test can hold

- **node-b's driver reports `sw_thermal_slowdown: Active` at 55 C and 13 W idle**, flickering in
  lockstep with `sw_power_cap`. D18's guard believed it and that machine yielded within twenty
  seconds of every job. `Gpu::is_hot` now requires the thermometer within `THROTTLE_MARGIN_C` of
  the threshold before a *reported* throttle counts.
- `pool.sh` kills the supervisor and leaves its trainer holding the card. Clear orphans with
  **`kill -TERM`, never `-9`** - SIGKILL wedges the GPU until the machine reboots.
- node-b has no `bitsandbytes` unless installed by hand; `--optimizer adamw8bit` refuses rather
  than downgrading, which is the design working.


## Measured, unfixed (2026-09-04)

- **The planner over-estimates a full-weight stage by 60%** (13-22% when re-measured on 2026-09-29;
  see `SESSION_LOG.md`): `needs 5.14 GB but only 5.09 GB is usable` against a measured 3.222 GB. It misses by 50 MB and plans a 2-stage pipeline, which has
  one group and therefore no DiLoCo. At 360M on this pool **batch 3 plans G=2 x P=1, batch 4 does
  not**, and nothing says why.
- A plan deeper than `p_min` blames "pinning 0 layers to the submitter" even when nothing is
  pinned; the real reason is in `last_error` and is discarded. **Fixed since**: `solve` names it.
- **The orchestrator is unreachable for 1-2 minutes during every outer step.** (**Fixed since**:
  the averaging runs off the event loop, and D29 made it 9.2 s.) Nothing breaks -
  the stall clock and the liveness check both allow the whole exchange now - but that is why those
  allowances exist, and it will get worse with more groups.


## Two numbers in different languages (the 2026-09-04 shape)

- **`POOL_IDLE_TIMEOUT` must stay below `KEEPALIVE_S`.** uvicorn closes an idle connection at 5 s,
  reqwest pooled it for 90, so every request slower than 5 s got a closed socket and reported
  `error sending request for url`. A Rust test reads `KEEPALIVE_S` out of `orchestrator.py`.
- **`sync_meta`, never `get_sync`, to ask about the outer step.** `get_sync` reads both blobs -
  1.45 GB at 360M - and six of nine callers wanted `outer_step`. `download_sync` must return 202
  on `None` (step open) and only fall through to `sync_fetch` on `-1` (legacy blob).
- **Read optimiser state from `opt.state`, never from `opt.state_dict()`.** For bitsandbytes they
  are different: `opt.state[p]` holds `state1`/`state2`/`qmap`/`absmax` as tensors, while
  `state_dict()` packs them into one opaque `__bnb_optimizer_quant_state__`. Reading the state dict
  captured the step and nothing else, wrote 17 KB for a 135M stage, and reported success.
- **Which merge runs is decided by size.** `adapter.merge` is in memory, `merger.merge_to` streams,
  and a 360M checkpoint takes the second. Anything a merge has to carry - `MERGED_METADATA`, the
  optimiser's scalars - has to be added to both, or it survives on small models and vanishes on
  large ones, which fails where nothing is watching.
- **A scalar's Python type is load-bearing.** bitsandbytes' kernel declares `int step` and refuses
  a float; `torch.optim.AdamW` accepts either, so every unit test passed while a live resume died
  on its first optimiser step.
- **Optimiser state is keyed by canonical parameter path and is optimiser-agnostic.** It used to
  walk `named_modules()` for `LoRALinear` and look for `exp_avg`/`exp_avg_sq`, so a `pretrain`
  stage wrote nothing and `adamw8bit` wrote nothing in either mode, silently. Tensors keep their
  own dtype on load: casting to the parameter's dtype destroys a quantised buffer. A pre-training
  stage now uploads real bytes for this - 724 MB at 362M with `adamw8bit`, and past
  `MAX_ADAPTER_BYTES` with plain `adamw` on bf16.
- **`_reject` settles before it clears the plan.** `meter` reads each stage's layer range out of
  `job.plan` and returns nothing without one, so settling after that line pays nobody and looks
  exactly like settling correctly. Recovery is the caller that matters: a job whose pool went away
  has usually trained for hours, and `_reject` was the only terminal transition that did not pay.
- **A job's step target is `job.steps` on the payload, not `stages[].steps`.** The latter is null
  until a trainer reports it, so anything drawing progress against it shows a full bar on a job
  that has not started.
- **Do not condemn a machine while an outer step is in flight.** `sync_open` covers the barrier;
  `_at_a_sync_boundary` covers the averaging and the fetch after it closes.


## What shrink cost, and what now guards it (2026-09-08)

- **The barrier's deadline was only evaluated by an upload**, and the group that has not uploaded
  is the one that left. An open outer step is also what forbids condemning a quiet machine, so the
  two rules wedged each other and `G` could never drop. The symptom was not a stall: each trainer
  hit its own 600 s `--sync-timeout` and carried on with its own weights, so **the run kept
  stepping and had quietly stopped being data-parallel**. `close_stalled_sync` fires from
  `download_sync` - the waiting stages are the ones that want the answer, and `Dispatcher.tick` is
  `@guarded`, so the dispatcher can never be the one to average.
- **Closing an outer step is a compare-and-set.** Two callers can both pass the "this can close"
  test and both average, which `accept_sync` called harmless and was, until `_outer_step_closed`
  gained a miss count, a lease renewal and group admission. Measured at 2m25s apart on one disk.
  **`drift` of exactly 0.0 on a step that is not the first is the signature of a duplicate close.**
- **Pay a machine before you delete the rows it is paid from.** `meter` reads
  `job.progress.stages` and `job.plan`; `drop_group` and `replan_group` clear both, so a departing
  machine was not paid zero, it was absent from the ledger. `settle_departed` is the call, and it
  goes before the deletion.
- **Two trainers on one machine share a corpus cache key**, so they shared `.partial` too and the
  first rename killed the others. `.partial-<pid>`, like `provision`'s `.staging-<pid>`.


## A shield needs a duration (2026-09-08, and the third of these)

- **`_room` declined to act while an outer step was open, and neither half of that condition can
  expire once the room is gone.** `sync_open` stays true for a group that will never upload;
  `_at_a_sync_boundary` reads a step count only a report can move. A room empties *mid-interval*,
  so the ordinary case was a job **rejected** rather than hibernated, which is the outcome D23
  exists to prevent. `last_report_at` is the discriminator, on the dispatcher's monotonic clock.
- The pattern, now three times: Sprint D's barrier deadlock, the double-close, and this. **A rule
  that is correct in isolation, wedged by another rule that is also correct.** None was visible to
  a unit test, and two of the three had a test that passed through the fix because its setup
  contradicted its own docstring.
- **A checkpoint outlives its topology**, verified: `G=3, P=1` at step 60 loaded at `G=2, P=2`,
  each stage reading 137 tensors and writing its own 136, merging back to exactly 272 per group.
  **Read overlap is not write overlap** - every stage holds the whole model object, so reading one
  tensor twice is normal; writing it twice is what `merger.plan` refuses.


## Device identity (D24, Sprint F)

- **The key is the identity; the fingerprint is metadata bound to it, never the reverse.**
  `device_id = blake2b(public_key, 16)` is *derived*, so two orchestrators reach the same answer
  and a device names itself before anybody has heard of it. A fingerprint is a claim a machine
  makes about itself, and anything a worker computes a worker can forge.
- **Two languages compute both numbers**, so `worker/src/identity.rs` and
  `daemon/models/identity.py` are pinned against each other **on the digests, not just the block
  text**: identical text with a different blake2b digest size passes a text comparison and still
  gives one laptop two identities. Change one side and both tests fail, which is the point.
- **`GPU-XXXX`'s four characters are not the protection.** 32^4 is about a million. Single use, a
  five-minute TTL and the rate limit are, which makes `RateLimit` load-bearing rather than a nicety.
- **A nonce is spent even when the signature is wrong**, or single use is only single *success*.
- The private key is a 0600 file, **not** the OS keystore the design asks for, and the code says so
  rather than implying a protection it does not have.
- The device-to-session binding stops the naive claim and nothing stronger: anyone with the
  enrolment secret can still register under another node's label. `/devices/resume` is the strong
  path.
- **`dscp-worker identity`** prints the block and the digest, which is how O5 is measured. Measured
  2026-09-09: stable across repeated runs on node-a and node-c, and **`chassis_uuid` is empty on
  both** - `/sys/class/dmi/id/product_uuid` is root-only and the worker is not root.
- **Publishing to the event hub never happens under the shared lock.** Every publish is at a call
  site after the locked work returned, and `Dispatcher.on_tick` exists so the loop's own publishes
  happen after `tick` releases it. `daemon/api/events.py` cannot take that lock and does not know
  it exists.
- **Do not test an SSE endpoint with `client.stream`.** The body never ends and httpx's ASGI
  transport runs the application to completion, so the suite hangs rather than failing. Ask the
  `StreamingResponse` for its headers instead.
- **`cargo build --manifest-path worker/Cargo.toml` from the repo root ignores
  `worker/.cargo/config.toml`**: cargo reads that config relative to the working directory, so the
  target-dir redirect silently does not apply. `verify.sh` did exactly this and built a second
  2.1 GB tree inside the repo while the config's own comment said there was one. It exports
  `CARGO_TARGET_DIR`, read out of the config, now. `release.sh` does `(cd worker && ...)` instead.


## What an outer step actually costs (O2, measured 2026-09-09)

`scripts/ops/bench_sync.py` - real shards, real endpoint, no GPU.

- **362M, two groups: 107.9 s.** Which is the "unreachable for one to two minutes per outer step"
  field note, reproduced synthetically. Four groups is 178.5 s; growth is sublinear, about
  `N^0.72`, so **ten groups extrapolates to ~344 s**.
- **RSS 58 -> 66 MB, and flat from two groups to eight.** Memory is not what stops this scaling;
  the streaming rule already did its job.
- **The averaging is 105 s of that 108 s. Every non-closing upload together is 3.0 s, so I/O is
  2.9% of the window** - 290 ns per float, which is what an interpreted loop costs.
- **int8 pseudo-gradients therefore do not fix it.** They cut bytes fourfold, and bytes are 2.9%.
  What would fix it is not doing the loop in interpreted Python, which collides with the reason
  there is no tensor library on the orchestrator. `_advance` is one function shared by both paths,
  so whatever replaces it replaces it once.
- **The averaging happens inside the last upload**, not after it: `accept_sync` closes the step on
  the POST that completes the barrier. Timing uploads as a block measures nothing and reports a
  closed window of 0.0 s.


## A new job field needs the *binary* deployed, not just `daemon/` (2026-09-09)

`rsync daemon/` and `cp trainer.py` are two thirds of a deploy. The workers run
`$DSCP_HOME/bin/dscp-worker`, so a field that crosses the assignment JSON still needs the **Rust
struct that parses it**, which means the installed binary. Symptom: `warmup_steps` reached the
assignment reply, `--warmup-steps` never reached the command line, and the run trained at peak
learning rate from step 0 while every surface reported the warmup it had asked for. Check the
trainer's own argv, not the API's reply.

Also: **build from inside `worker/`**. `cargo build --manifest-path worker/Cargo.toml` from the
repo root ignores `worker/.cargo/config.toml` and writes to a different tree, so the binary you
then copy is the one you did not just build.


## The loss-spike rollback rewound forwards (found by O1, 2026-09-09)

- **`checkpoint_step(job)` returns the *latest* checkpoint, and checkpoints land on their own
  schedule**, so the newest is routinely *after* the step that spiked. `rollback_spiked_groups`
  took it unconditionally, so a group spiking at 101 was rewound to 119 - back into the weights
  that spiked, which it re-detected at once. The loop ran until `MAX_ROLLBACKS` was spent going
  nowhere. It takes `before=` now.
- **And there is nowhere earlier to go.** `put_adapter` is `INSERT OR REPLACE` keyed by
  `(job_id, node_id, kind)`: a stage keeps exactly one checkpoint and each destroys the last. So
  PaLM's mitigation - re-run the same batches from an *earlier* checkpoint - is only available when
  the single surviving checkpoint happens to predate the spike. Refusing is the whole of the fix
  without checkpoint history, and history is a separate decision with a disk cost.
- **Every test in `test_rollback.py` stubbed `checkpoint_step` with a constant**, which is exactly
  why a bug in *choosing* the checkpoint survived all of them. The stub honours `before` now, and
  one test uses the real thing.


## Two ways one experiment measured itself (O1's second attempt, 2026-09-09)

- **A stage that finished the run is not a stage whose trainer died**, and at
  `assignment_for` they are identical: the supervisor polls again either way,
  because its trainer exited. RUNNING is allowed there so the second can rejoin,
  so the first was handed the same assignment back with `resume_step` of -1 and
  trained the whole run again from random init, into the same eval curve, under
  a job reading `running` with `restarts: 0`. **With `G > 1` this is the normal
  case, not an edge** - the groups finish minutes apart by construction, so the
  faster one restarts every time.
- **A second DSCP worker on the machine read as foreign GPU load.**
  `ForeignGpu` fires only while `training()` is false, which was true for the
  minute between accepting an assignment and having a trainer - provisioning and
  a cold model load. Two workers on one laptop each yielded during the other's
  step; the orchestrator excused the yielded group, and four of ten barriers
  averaged one group while the run went on reporting as data-parallel. The guard
  is committed from assignment acceptance now. For an experiment that owns the
  machine, `DSCP_GUARD_GPU=0` is the switch.
- **Both were invisible in the job payload and loud in the orchestrator log.**
  `excused_groups`, `group_restarts` and the closed outer-step count are what
  say whether a run is comparable, and a held-out loss without them is a number
  that looks like a measurement. `o1_momentum.py` records them beside every
  result and prints NOT COMPARABLE when either is non-empty.


## The dashboard's contrast is measured (2026-09-09)

`scripts/ops/contrast.py` parses `dashboard/app/globals.css`, resolves both
themes and computes WCAG ratios for the pairs the components actually render;
`verify.sh` runs it, including under `--fast`. **The pair list is read off the
components, not generated** - a cross product reports combinations nothing draws
and had the signal chip wrong (it is `--signal-ink` on `--signal-soft`, never
`--signal`). Light is authored separately, so `--hot` on `--hot-soft` failed
there at 3.84:1 while passing in dark. `.focusable` is no longer opt-in: the
ring is on every interactive element, because a class you have to remember gets
forgotten on exactly the screens nobody tabs through.


## The scan guard was sized on the lease (found by O1, 2026-09-09)

- **`Batches._guard` was `4 * batch + width_of_span // count`** - windows-of-span
  per window-requested. About 1 while a lease covered the whole run, and
  **exactly 0 once D25 made a lease one outer-sync interval long**: 200 positions
  against a 2000-window run floors to zero. So **every job with `sync_every` set
  has run with `4 * batch` windows of slack**, and dies the first time that many
  held-out windows fall together - one position in 10,000 at holdout 0.1 and
  batch 1, against about 2,000 positions read per group per run. A coin flip
  whether a run survives, which is why it looked intermittent. `scan_guard`
  sizes it on the holdout, which is what it steps over, and a lease renewal no
  longer recomputes it.
- The message it died with named the two things that were not true: "the corpus
  is too small or almost all of it is held out", on 124,267 windows with 256
  held out.
- **A `SystemExit` with a message forwards no `error` event.** So
  `job.progress.failed` is never set, the dispatcher never recovers the group,
  `group_resume` stays unwritten, and the assignment falls through to
  `job.resume_step` - which is -1, and -1 means random init. One dead trainer
  cost the whole run, silently, with its own checkpoint on disk. A stage asking
  again mid-run resumes at **its own group's** checkpoint now, not the best
  complete group's: another group's further-on checkpoint is weights it never
  trained toward.


## The data partition lost a night of writes (2026-09-09, repaired 2026-09-23)

- **ntfs3 near full stalls on freeing, and the writes queued behind the stall are lost if the
  machine goes down.** At 98% full an `rm -rf` of one job's shards sat in uninterruptible `D` for
  over half an hour. Everything written after it - a branch ref, git's index, four files, the
  deletes of 6 GB of checkpoints - was gone after the next boot, while `dd oflag=direct` had
  written at 1.9 GB/s at the same moment. The device was fine; the driver's bookkeeping was not.
- **A commit made during the stall captured a file as zeros**, and it was pushed: `RESUME.md` at
  `40810cb` is 11,109 bytes of NUL. Git hashed what the page cache handed it. Nothing in the
  pipeline checks for this, so a scan for all-zero blobs is the check after any storage event.
- **A missing loose ref falls back to `packed-refs` silently.** `master` read as a commit from
  August 19, and a missing index read as every file staged for deletion - 457 of them - which looks
  like catastrophe and is two small files. The pushed history was intact, so the repair was a
  fast-forward, `git read-tree HEAD`, and restoring four files from the pushed commit.
- `df` and `du` block behind the stall and are useless as a progress check. `stat -f <mount>`
  does not block.

## Wire + Wi-Fi, found by the namespace harness (2026-09-23)
`scripts/ops/netns_pair.py` builds two machines and a link-local-only cable out of rootless network
namespaces on node-a, and runs the real orchestrator, workers and trainers. Its first runs found
two defects that no unit test could, because each needed a real process on each side:

- **A multi-group job with no dataset never synced.** `--groups` and `--group-id` reached the
  trainer only inside the dataset block, so with the smoke corpus the trainer believed it was the
  only group and `_sync_due` was always false, whatever `--sync-every` said. Two groups trained side
  by side with no error anywhere. Both are now always passed (`worker/src/main.rs`).
- **The orchestrator on `::` refused IPv4.** asyncio sets `IPV6_V6ONLY`, so a worker reaching it
  over Wi-Fi got connection refused while one on the cable would have got in. The launcher now
  builds one dual-stack socket.

And one that cost a run and no code: cargo from the repo root ignores `worker/.cargo/config.toml`
and builds into `worker/target/`, so the harness ran the previous binary (GOTCHAS, *Wire + Wi-Fi*).

## Sprint K: the raw wire and the desktop app (2026-09-23)

- **The codec, not the socket, was the hop.** A bare socket round trip was 15 us and the same bytes
  through safetensors and `Channel` were 175-270 us; a 4 MB activation took 2.2 ms to encode, as
  long as 10 GbE takes to carry it. Kind 4 (D30) cut encoding to 42 us and raised bulk throughput 1.5-2x;
  the cable harness's 36 losses were identical to the bit before and after.
- **The dashboard drew a rule above every label, and nobody had seen it.** Tailwind's `overline`
  utility (`text-decoration: overline`) matched the design system's `.overline` class. Found by
  screenshotting the desktop app, which imports the same CSS; both configs now blocklist it.
- **An idle desktop window cost 13.5% of a core.** The dashboard's infinite breathing dot (4-5
  points in WebKitGTK) and a full re-render on every unchanged two-second poll. Now 3.6%.
- **Seventeen ledger tests failed after an image rebuild, with no code change.** The lock had pinned
  `sqlmodel` 0.0.38 for weeks; the rebuilt image was the first to install it, and it refuses the
  naive datetime `datetime.utcnow` returned. `TaskRecord.completed_at` is now aware UTC.
- **A Hyprland virtual output moved the user's monitors.** Creating one on node-a to screenshot the
  app re-positioned the HDMI screen and changed a workspace; it was removed and the layout restored.
  UI checks now render WebKitGTK offscreen (GOTCHAS, *Offscreen WebKitGTK needs compositing off*).

## The first real cable (2026-09-24)

Level 1 of `CABLE_TEST.md` between node-a and a student's Arch laptop. The cable works (585 MB, every CRC matched, 58 MB/s each way against 6-14 MB/s on Wi-Fi); four things around it did not.

- **`Cannot assign requested address` on the cable.** B's port was still on NetworkManager's default `Wired connection 1`, retrying DHCP, and its `fe80::` address changed once `dscp-cable` was brought up (`...22a1:b7de...` to `...edd7:c7a5...`). Adding a profile does not activate it. The guide now has `nmcli con up dscp-cable` and a check of `nmcli device`; `link_check.py` explains errno 99 on a link-local path and `check` reports what NetworkManager is doing with each wired port, duplicates included (an Enter pressed half way made two `dscp-cable` profiles, one without the link-local settings).
- **A stale link speed.** Both ends reported 100 Mb/s while carrying 464 Mb/s. `link_check.py` said "negotiated only 100 Mb/s, get a Cat5e cable", which would have sent someone to buy a cable they did not need. It now re-reads the speed after measuring and calls a rate the speed cannot carry what it is.
- **`doctor` said READY with 4.7 GB free**, and `provision` then refused: it needs 12 GB. Both now read one constant, `PROVISION_MIN_GB`, and `doctor` says BLOCKED.
- **Two Wi-Fi networks.** The laptops were on "Nepa works" and "Nepa works 1"; the Wi-Fi path answered in one run and not the next. `link_check.py` now prints each laptop's network and warns on a mismatch.

Also found: `link_check.py serve` would stream for as long as a peer asked and read frames up to 256 MB, on a listener any laptop on the Wi-Fi can reach. Capped at 30 s and 1 MiB frames, and the guide's firewall rules are scoped to the cable port and the other laptop's address. The test day ended with `serve` still listening on node-a; it was stopped.

## A rollback that restored nothing, and int8 against a trained model (2026-09-28)

- **A loss-spike rollback froze no checkpoint.** `rollback_spiked_groups` recorded the step to rewind to and restarted the group, and a rewound stage then fetched `/resume`, which served whatever the resume point already was: a file frozen by an earlier recovery, the latest global weights, or a 409 and a fresh start. None is "the weights at the rewound step". The rollback now freezes exactly the shards it chose, and `/resume` takes the worker's resume step and serves nothing newer (weights) or nothing but that step (moments).
- **And it could rarely choose anything**, because each stage kept one checkpoint and each destroyed the last, so the newest was usually after the spike. Each stage now keeps the previous one too (`<kind>-prev`, files named by step, the third deleted), and a stage rewound past its checkpoints overwrites the future it abandoned rather than keeping it as history.
- **int8 with one scale per token cost a pretrained model +0.028 held-out loss** (SmolLM2-1.7B at four stages, forward only; +0.013 on SmolLM2-360M). Trained models carry massive activations - 41,216 at a cut, a typical token's largest value about 60 times its median - and one scale per token rounds the rest of that token to zero. D32's first measurement, a 135M model trained from scratch for 3000 steps, had not grown them. One scale per 32 values: -0.0000 and -0.0001.

- **`/resume` served an empty checkpoint.** Starting O1's orchestrator re-dispatched a job a 2026-09-09 attempt had left running in `o1.db`; its global-weights file had since been deleted, the store reads a missing file as empty bytes, and `/resume` answered 200 with no body. The trainer died on "header too small", twice, before the O1 runs started (they were unaffected). A checkpoint whose file is gone now reads as absent, which the worker already handles as a fresh start.

## The first late merge (Sprint H, 2026-09-28)

A first implementation (f7976f2, from another agent) applied a late group's delta to the global weights on arrival. Four defects, each reproduced by a test on the streamed path before the rewrite (D33):
- **It was erased by the next close.** At `mu = 0` a close is the plain mean of the groups and never reads the previous global weights; one close after a late merge, 1e-8 of it was left.
- **It raced the close.** It read and rewrote the global weights with no compare-and-set, so a close finishing during it was overwritten and the step counter went from 3 back to 2.
- **A late group outweighed an on-time one**: 0.574 of its pseudo-gradient against 0.333 at three groups. The share `1/G` was missing.
- **Staleness 4 had no base.** Four steps were kept and the fifth was needed; a missing base fell back to the current weights, which merges a different vector. The one-step test passed only through that fallback.

It also kept a float32 direction vector the size of the model, read and rewritten in full on every outer step, including the streamed one. At 1-2B that is the 7 GB orchestrator's whole memory again (see *Where a whole model may not be held*).

**Found setting up the acceptance run, in both versions: a group that fell behind stayed behind in its labels.** The trainer labels an upload `step // sync_every`, and a group handed the weights of step 5 after uploading step 3 still called its next upload step 4. Every later upload was late, and was measured against the weights of a step it had never started from. `x-dscp-outer-step` now says the step the weights are from (it said the step asked for, plus one), the supervisor writes it beside them (`<stem>.served.json`, with the re-seed flag, which replaces the `.reseed` file), and the trainer shifts its later labels by the difference.
A merged late group also has its missed count reset, before the drop check reads it: a group always one step late is slow, not lost.

## The planner refused a 14B the pool could hold (2026-09-28)

Asked for QLoRA on Qwen2.5-14B at nf4 across node-c (12 GB) and node-a (6 GB), `recompute: block`, `loss_chunk: 128`, it answered "stage 1 on node-a needs 5.20 GB but only 4.70 GB is usable", with most of node-c's 11.1 GB unused. Two causes in `_assign_layers`:
- **The check forgot the loss chunk.** The shares were weighted with the chunked logits, and each stage was then checked against the whole vocabulary's: 152,064 logits per token charged to a last stage that never allocates them.
- **Proportional shares were final.** Weighted by what is left for layers, they cannot see that activations and the ends cost differently per stage; a stage over its card now hands layers, one at a time, to the stage with the most room before the job is refused.

With both, 7B, 8B and 14B all plan across the two cards at seq 512 and 1024 (14B: node-c 0-37 at 8.4 GB, node-a 37-48 at 3.8 GB).
Still true and not changed: a model node-c could hold alone is split anyway, because P=1 tries a group per machine and node-a cannot hold one; the warning then blames "no shallower arrangement".

## QLoRA could not be split, and streamed stages rounded RoPE (2026-09-28)

Found preparing the 7B split on node-a and node-c.
- **nf4 never streamed.** `load_stage` sent quantised dtypes to `from_pretrained`, which quantises the whole model onto the card before a stage can drop a layer. Every machine needed every shard, and a 6 GB card could not hold the tail of a 7B at nf4: D21's QLoRA-at-7-40B case was unreachable. nf4 now goes through the streaming loader: owned linears become `Linear4bit` on meta and are quantised as they stream, with transformers' own `Params4bit(value, **old.__dict__)` step, so the result is `from_pretrained`'s model to the bit - state dict, quantisation statistics and logits (SmolLM2-360M, and a GPU-only test).
- **Streamed stages cast RoPE's buffers.** The streaming loader cast every floating buffer to the run's dtype, and `from_pretrained` keeps `inv_freq` in float32 at any dtype. At bfloat16 SmolLM2-360M's logits moved by up to 0.46 against the model's own forward, on every streamed run since the loader existed. Buffers are now moved, not cast.

The GPU test skips in the test images (no CUDA, no bitsandbytes). On node-a: a scratch `uv venv --system-site-packages` over the runtime's python, `uv pip install pytest`, then `pytest tests/unit/test_trainer.py -k nf4_stage`.

## A Wi-Fi boundary reported as a cable (2026-09-29)

Found finishing the 7B split: node-a's worker logged `link to node-c 24.4 MB/s over wired`, and the job's boundary said `via: wired, cable: true`, while node-a's route to node-c left through `wlp4s0` with its Ethernet port down.
A routed candidate was labelled by the **peer's** interface alone, and node-c's virtio NIC (`enp6s18`) passes netdev's "physical" test, so it advertises as wired.
The same rule would call every wired lab desktop's link to a laptop on Wi-Fi a cable, which is the ordinary lab.
`wired_routes` (the orchestrator path) already checked this machine's end; `netif::dial_list` and the link probe did not.
Both now label a routed path by the worse of its two ends (`netif::path_kind`, over the kernel's egress interface); on node-a the path to node-c now reads `wireless`.
Every boundary recorded as `cable: true` before this, other than O11's real cable and `netns_pair.py`'s link-local one, is suspect: the Qwen3-4B split of 2026-09-28 crossed Wi-Fi.

## Accepting Sprints F and G found what their tests could not (2026-09-29)

Two workers on node-a with their own keys, an orchestrator restarted under them, real jobs, and the portal walked in Chromium.
- **A device's credit stopped reaching it after its first job.** The poll loop re-registers after every job and after an orchestrator restart, with a client built without the device id, so each later session was bound to nobody.
- **Nothing wrote `session_jobs`.** Only the tests did, directly, so on real machines "Runs joined" was 0 and every job had no participants.
  The test that covered it wrote the rows itself, which is the pattern the next test in the file warns about.
- **`job_state` was never published for a job that started, failed, finished or was cancelled**: only the dispatcher's own transitions published it.
- **The survivor of a failed job trained on alone.** Its supervisor stopped the trainer only on `cancelled`, and heard the state only in reply to progress, which a trainer waiting at a sync or tokenising a corpus never sends. A 30 s keepalive and `failed` fixed both; a cancel reached two silent trainers in 9 and 21 s.
- **`route` links were refused.** The orchestrator labels a registered address that is not an endpoint `route`, and `/workers/link` rejected that label, so every probe of a worker reached that way was discarded.
- **The portal:** the chip said Working for any attached machine, a finished 20-step run read "19 / 20", and six pages scrolled sideways at 320 px.

## A laptop that left a running job came back wrong (2026-09-29)

Found reading the sync path for Sprint I, then reproduced on node-a: one worker of a two-group run stopped after outer step 2 and started again.
- **It resumed from fresh weights.** The orchestrator resumed it at its group's own checkpoint, a shard, and `/resume` serves only a frozen file or the global weights: 409, so the trainer started fresh while reporting the step. The single-group case the O1 fix was written for had the same 409; its test checked the step it was told and never fetched it.
- **Its first upload was labelled outer step 0**, from the loop index, while the job was at step 2. The orchestrator answered "already closed" and dropped the interval, and the other group waited at the barrier for the next one.
A rejoining stage now resumes at the last outer boundary from the global weights (or from a frozen checkpoint in a job that has not synced), and labels come from the absolute step. On the fixed code it resumed from step 40's weights and uploaded as step 2.

**And the orchestrator dropped four kinds of trainer event** as unknown - `sync`, `synced`, `sync_failed`, `lease_renewed` - which is the "progress events were not all applied" warning on every run. `synced` now carries each barrier's wait and is counted, `sync_failed` is counted per stage with its reason (a stage that gave up on a sync trains on alone, and the orchestrator never heard it), and the other two are acknowledged.

## The planner sized generation as training, and forgot its own coefficients on restart (2026-09-29)

- **A `generate` stage was charged for a backward pass.** Activations for every layer and fp32 logits for the loss, neither of which inference keeps: the Qwen2.5-7B nf4 split planned 9.44 and 4.77 GB and used 4.04 and 1.91. It is now one layer's transient activations and compute-precision logits (`logit_inference_bytes_per_token`); for the split that ran, 3.92 and 1.96.
- **A stored profile kept only its weight coefficient.** Activation and logit coefficients came back as zero, so every recovery or admission after an orchestrator restart planned stages as though they stored nothing - the direction that admits a plan and runs out of memory. All of them are stored now.

## Sprint I on node-a and node-c: better, and not accepted (2026-09-29)

Run on real hardware (SmolLM2-135M LoRA at seq 1024, `sync_every 20`, `eval_every 20`, 200 steps):
- **With `adapt_rates: false` (control arm):** node-c (RTX 5070, 94.3 ms/update) waited 64.3 s (74.9% of wall clock) at sync barriers for node-a (RTX 3060 Laptop, 279 ms/update); node-a waited 10.8 s (12.6%). Held-out loss: 2.5669 (node-c), 2.5681 (node-a).
- **With `adapt_rates: true`:** orchestrator measured per-update times and set node-c's rate to 2.96. node-c took 348 extra micro-updates (2.93 updates/step).
Compute time between groups matched to within 65 ms, and stages arrived at outer syncs within 0.8-1.0 s of each other.
node-c barrier idle time fell by 41 seconds (from 64.3 s down to 23.3 s, 29.3%).
**First recorded as accepted; it was not.** The criterion was under 10%.
node-a's 14.5% is the sync's own transfer, which `waited_s` includes and every group pays, but node-c's wait beyond it was still 12.5 s (15.7%): not transfer, imbalance.
Its causes: the first interval runs at rate 1 (about 3.7 s), and node-a's interval held about a second a close that per-update time never saw - its upload crossing Wi-Fi to the orchestrator on node-c's host, and its held-out eval at every close at a third of node-c's speed.
**Fixed:** the orchestrator now stamps when each close happens and when each group's next upload lands, takes each group's fixed cost from that span, and sets rates so the predicted arrivals meet (D35).
Re-run on the same pool after the deploy: node-c's wait beyond node-a's fell from 55.2% (rates off) to 0.0% (rate 3.32), which accepts it.
**Also found on the re-run:** node-a's worker, started from an agent's shell, had exited without a clean shutdown (its `status.json` never said `stopped`), most likely with that shell, and was still listed as registered, `draining`. The first control arm was planned on node-c alone and had to be discarded. Start a worker with `setsid nohup ... &` and check both machines are in the plan before reading a comparison.
Held-out loss was inside the noise floor (2.5675 vs 2.5671).

## O14 answered: int8 pipeline boundaries over Wi-Fi (2026-09-29)

Timed two-machine Wi-Fi benchmark on real hardware (pre-training SmolLM2-135M at seq 2048, 2 stages split 0-24 on node-c and 24-30 on node-a over real Wi-Fi, 30 steps):
- **`boundary_codec: "none"` (bf16):** 34.94 s wall across 30 steps (1.1647 s/step), 568.2 MB moved between stages.
- **`boundary_codec: "int8"`:** 21.45 s wall across 30 steps (0.7150 s/step), 302.8 MB moved between stages.
Step time fell by **38.6%** (1.63x speedup), beating the one-third requirement; wire bytes moved halved (47% reduction).
Together with the LoRA quality validation on 2026-09-28 (2.3788 vs 2.3787 control on SmolLM2-1.7B), O14 is fully answered and `boundary_codec: "int8"` is the API's default.

## A worker installed from a release had no trainer (2026-09-30)

Found while cutting v0.9.0: the trainer and `daemon/` reach a machine only through `deploy.sh`, and a release is a binary.
So a worker installed with `install.sh` or the desktop `.deb` said READY in `doctor` and then failed every assignment with `no trainer at <home>/repo/worker/trainer.py`, retrying forever while the job sat in `planned`.
Reproduced with v0.9.0's first build on a fresh `DSCP_HOME`.
Every machine this project ever ran on was set up by `deploy.sh`, and every release test (`test_install.sh`, `test_upgrade.sh`) checks that the binary installs and verifies, not that it can train, so v0.6.0 to v0.8.0 all shipped this way.
**Fixed** (`worker/build.rs`, `worker/src/embedded.rs`): the build packs `worker/trainer.py` and every `daemon/**/*.py` into the binary (68 files, 1.3 MB), and the worker unpacks them once into `$DSCP_HOME/src/<digest>/`. That is the default; `DSCP_REPO` still overrides it. `doctor` reports which copy a job would run, and fails when there is none.
The same fresh home then ran a 10-step job to `done` and its result downloaded.
The binary and the trainer are now one version by construction, and the release signature covers both.

## A single-stage group never synced its final norm (2026-09-30)

Found building the peer outer sync (`../design/PEER_SYNC.md`): on `netns_switch.py --train` a peer step loaded 74 tensors where the hub had served the same job 73.
The global weights held all 74 in both arms; the hub's slice dropped one.
**`_slice_entries` and `for_layers` chose non-layer tensors with `is_embed if embedding else (head and not is_embed)`**, so a stage holding both the embedding and the head, which is every stage of a single-stage group, was served the embedding and never the head's tensors.
Every group of one stage therefore trained its final norm on its own for the whole run and never averaged it, and on a model with an untied `lm_head` the whole output projection would have been the same.
Pipelines of two or more stages were not affected: their last stage holds the head without the embedding.
Nothing caught it because every test sliced for one end or the other, never both, and the trainer loads whatever the file holds.
**Fixed**: `(embedding and is_embed) or (head and not is_embed)`, in both copies; a test slices for both ends with each slicer. The same run afterwards served 74.

## Colliding link probes made a gigabit switch look like Wi-Fi (2026-09-30)

Found the same day: three workers on a shaped gigabit switch (`netns_switch.py --train`) measured each other at 29-58 MB/s as often as at 113-118, and the job's planner could not see one wired island.
Idle workers probe at the same moments, and two probes into one machine share its port, so each measured about half of a 119 MB/s link: below D28's 60 MB/s threshold for "wired". Each measurement replaced the last, and a pair was not asked again for ten minutes.
On a real lab switch with several machines starting together this would have split islands at random, and a peer outer sync would have fallen back to the hub for no reason anyone could see.
**Fixed** (`daemon/node/workers.py`): a measurement lower than the pair's best over the same kind of path within ten minutes does not replace it, since contention only ever lowers a number; and a wired path measured below cable speed is probed again at the next round rather than in ten minutes. The next run found the island at once.

## Laptops were paid for steps they never ran, or not at all (2026-09-30)

Found by the pilot rehearsal's own checks once it ran its two days through: of three machines, one was never paid, one was paid twice over, and the job's shard directory grew every night.
- **Credit counted from step 0.** `corroborated_steps` paid a stage `step + 1`, and a finished trainer reports `steps` as the job's target, both absolute: a stage that resumed at step R was paid for R steps it never ran. Every group admitted mid-run and every job woken from a night resumes. A laptop admitted at step 110 was paid 157 microbatches for about 45 steps. **Fixed**: a stage records the first step it reported (persisted), and is paid from there to its last; every step is reported, so that is what it ran.
- **A re-plan replaced stages unpaid.** Waking re-plans the job, and `_register_stages` swapped in a new stage set; the old stages were never metered, so a laptop that trained through two days earned nothing. Also true of every whole-job recovery. **Fixed**: `plan()` settles the outgoing stages under the plan they ran in, and deletes their rows, as `drop_group` now does too: a paid stage's row that survived came back on the next restart and would have been paid again.
- **Shard rows went and their files stayed.** `clear_adapters` (every checkpoint freeze, so every night) and `drop_adapter` deleted rows only. **Fixed**: they delete the files too.

## A room that left one group at a time was rejected, not put to sleep (2026-10-01)

The rehearsal gained the event the day before the dry run actually had: machines that step aside (D18) rather than leave, as node-c did for another process on its card and node-a did on battery.
Standing aside itself held: a 20 s pause, a laptop aside for 150 s and the anchor aside for 150 s while both laptops trained on, each with no restart.
What failed was the night after them.
Three machines said goodbye ten seconds apart; each group was excused in turn, and the last was excused as well, because `healthy_groups` counted the two already excused as the healthy rest.
`_room` then never saw the pool empty, because a stage of an excused group counted as present.
With every group excused there was nobody to condemn and no pool to call empty, so the job sat for ten minutes and the stall clock **rejected** it: `nothing left that can hold this job: no peers offered`, at the end of the first day.
The 2026-09-30 rehearsal passed only because its departures happened to straddle an outer close, which drops an excused group from the plan.

Fixed: an excused group is not a healthy one (`JobQueue.healthy_groups`), and the room is whoever is still in the job (`Dispatcher._room`), so the last machine out is the room emptying and the job hibernates.
Guarded by `test_a_room_that_leaves_one_group_at_a_time_still_sleeps` and `test_the_last_group_is_never_excused_in_favour_of_ones_already_gone`, and by the rehearsal, which now includes the stand-aside events on every day.

## The orchestrator's memory grew with every group that joined (2026-10-01)

The same rehearsal failed its memory check: 108 MB on the first night, 150 MB two mornings later, where the 2026-09-30 run had gone from 103 to 118 and been noted as something to watch.
The growth followed admissions, which is when weights are served, not outer steps.
It was not Python's: with `MALLOC_ARENA_MAX=1` and nothing else changed, the same two days ran at 84 to 92 MB.
glibc gives each allocating thread its own arena and returns memory only from an arena's top, and the orchestrator handles 5-10 MB shards on a pool of forty threads, so every transfer stranded its buffer's worth of freed pages in whichever arena served it.
At the pilot's 1.7B adapters that is tens of megabytes a time, for a week.

Fixed: the orchestrator asks glibc for one arena before it starts a thread (`daemon/utils/memory.py`, called from `scripts/ops/orchestrator.py`), so no unit file or environment has to carry it.
The rehearsal's check (within 1.25x of the first night) is what guards it.

## The dry run's first job never used the laptop (2026-10-02)

Job `be83fe71d963`: SmolLM2-1.7B, nf4, LoRA, 1,000 steps, FineWeb-edu, on node-c (Tier 1) and node-a (Tier 2), both on 0.10.1, both `healthy` and dispatchable for the whole run.
It finished `done` in 455 s on node-c alone (363 ms a step, 49 outer steps, 0 restarts, 0 failed syncs, the 18.1 MB adapter uploaded and complete).
node-a was never given a stage, so the two-machine path was not exercised.

The cause is the job, not the pool: it was submitted at `seq_len` 1024 and `batch` 2 with `recompute` and `loss_chunk` left at their defaults, and at those a group needs 7.85 GB.
node-a has 5.33 GB usable, a group joins a running job only whole, and the planner does not split a group that fits one machine, so there was nothing node-a could be given.
The 1.83 GB that PILOT.md quoted for "seq 1024" was the figure with `recompute: block` and `loss_chunk: 128`, and the document did not say so.
The planner, asked again with the two machines as they were:

| `seq_len`, `batch` | `recompute`, `loss_chunk` | a group needs | fits node-a |
|---|---|---|---|
| 1024, 2 | none, 0 (as submitted) | 7.85 GB | no |
| 1024, 2 | none, 128 | 6.72 GB | no |
| 1024, 2 | block, 0 | 2.96 GB | yes |
| 1024, 2 | block, 128 | 1.83 GB | yes |
| 1024, 1 | none, 0 | 4.53 GB | yes |
| 512, 2 | none, 0 | 4.43 GB | yes |

Two things it did measure.
The planner's 7.85 GB was 7.63 GB at the trainer's peak, 3% over, which is the confirmation PILOT.md was waiting for at this model.
And the held-out loss did not move: 2.126 at step 9, 2.107 at its lowest (step 209), 2.126 at step 999. A thousand steps of this job are not evidence that it learns, and the week's curve should be read with that in mind.

Nothing told the submitter that a registered machine could not hold a group: the job's warnings named D16's one group per anchor and said nothing of the laptop.

Fixed: PILOT.md and RESUME.md state the job with the two fields.
And the planner now says it (`daemon/scheduler/topology.py`, for one-stage groups): "node-a cannot hold a group of this job and will not be used: a group needs 7.85 GB and it has 5.33 GB usable; `recompute: block` and `loss_chunk` lower what a group needs", which is that job's plan asked again.
A machine that can join at a later outer close is not named.
In the orchestrator from the release after 0.10.1; node-c's does not have it yet.

Submitted again with the two fields (`e7ee6b883b2e`), the plan was two groups of 1.83 GB, node-c's and node-a's, and node-a was training within the first outer steps.

## The first time accounts: where a step and a token go on a two-stage pipeline (2026-10-04)

Not an incident: the acceptance of Q1 (D38), and the first numbers it gave.
`netns_pair.py --scenario pipeline --steps 40` on node-a, the release worker, two workers offering 1.8 GB each of the one card, a veth pair as the cable.
All ten of the harness's checks passed, and every stage's account reached the coordinator's store.

| job | stage | compute | codec | wire | wait | disk | not covered |
|---|---|---|---|---|---|---|---|
| pre-train 135M, plain boundaries (`20f63f15f650`) | 0 | 62.7% | 0.8% | 0.5% | 26.4% | 9.0% | 0.57% |
| | 1 | 57.5% | 0.8% | 0.3% | 33.9% | 6.9% | 0.62% |
| the same with int8 boundaries (`5f225e5ca61a`) | 0 | 61.8% | 2.2% | 0.3% | 26.4% | 8.7% | 0.58% |
| | 1 | 57.4% | 1.2% | 0.2% | 34.9% | 5.6% | 0.57% |
| LoRA on 360M, layers 0-23 and 23-32 (`b2ce9774b973`) | 0 | 89.9% | 1.3% | 0.1% | 7.6% | 0.9% | 0.22% |
| | 1 | 54.1% | 1.3% | 0.1% | 43.9% | 0.4% | 0.19% |
| decoding 360M (`f2960d05253d`) | 0 | 55.2% | 0.2% | 0.0% | 43.9% | | 0.66% |
| | 1 | 42.6% | 0.5% | 0.1% | 56.5% | | 0.31% |

One generated token on the first stage, second prompt: 15.2 ms of compute, 0.11 of codec, 0.03 of wire, 9.6 of waiting for the other stage, which is the 39.7 tokens/s the job reported.

What it says.

- **The account covers the loop.** What no part covers is under 0.7% of the wall clock on every stage, and on the settled steps the four parts are 99.4% or more of the step's `ms`.
- **Nothing is over D38's gate except waiting.** The int8 codec is 2.2% of a step at most and the wire, on a veth, 0.5%; neither is a kernel to write.
- **The wait in training is the bubble, and it is the size the formula says.** Two stages and two microbatches is `(p-1)/(m+p-1)`, a third, and the pre-train's stages waited 26% and 34%. More microbatches is the lever, as `research/TENSOR_VS_PIPELINE.md` section 5 argued before there was a number.
- **Unequal stages wait unequally.** The LoRA run's second stage holds 9 of 32 layers and waited 44% of the run for the first.
- **Decoding leaves each stage idle about half the time**, 44% and 57%: one conversation occupies one stage at a time. That is what Q3's batch fills.

**What a synchronize costs, and why one step in ten.**
Compute and codec end on `torch.cuda.synchronize()`, or the card's work is charged to whatever waits for it next.
In alternating blocks of twenty steps on SmolLM2-360M (bf16, batch 4, 256 ids), a loop that settles after the forward pass, the backward pass and the update took 234.5 ms a step against 229.3 for one that never waits: 2.3% more.
That is an upper bound, since the real loop waits for the card anyway at `loss.item()` and at each encode, but it is over the 1% this was held to.
The harness could not settle it either way: two identical runs differed by 3 to 5% in step time.
So a training loop settles one step in ten, a tenth of that cost, and the run's totals draw the line between compute and codec where the settled steps did.

**Two of the harness's checks were stale and are fixed.**
Its "plain" pre-train had been int8 since int8 became the default (2026-09-29), so *int8 boundaries carried half the bytes* compared a run with itself: 50.5 MB against 50.5 MB.
And its inference job fitted one worker at a window of 256, so there was no boundary for *inference dialled over the cable* to see.
Both failed on the commit before this work; the first job now says `boundary_codec: none` and the inference job a window of 1024, which the planner splits 0-21 and 21-32.

What it does not show: a real link.
On a veth the wire is nothing and latency is nothing, so `wait` here is the other stage's compute; across two machines it will also hold the hop, and the two accounts have to be read together to separate them.

## The coordinator built the corpus and no worker did (2026-10-04)

Not an incident: the acceptance of the second half of N5.
node-a alone again, a coordinator from the checkout with `DSCP_HOME` pointing at a home that holds `models/SmolLM2-135M`, two workers with their own homes, an uploaded dataset of 404,760 bytes, two groups, 60 steps.
Job `99a883c3f8f6`.

| | |
|---|---|
| the coordinator | `corpus built here job_id=99a883c3f8f6 corpus=1e9644e51d610cf0317ac195938cf5bb.bin bytes=227354`, by `python -m daemon.data.build` as a process of its own |
| the workers | each logged `227354 bytes from the pool`; neither logged `building it for the pool` |
| the name | the coordinator's Python (the checkout's environment) and the workers' training runtime computed the same key, which is what the whole arrangement rests on |
| the job | done, 5 outer syncs a group, 0 missed, 0 restarts, nothing left half written |

On 2026-10-03 the same job had one worker tokenise and the other wait for it.

What it does not show: a coordinator started from the binary, whose own interpreter has no `transformers` and which then uses the training runtime's Python when the machine has one; that path is covered by its test and has not run in a job.
An `hf:` dataset is still built by a worker: the documents are not on the coordinator.

## A shard cut on the way up and one cut on the way down, and the job did not notice (2026-10-03)

Not an incident: the acceptance of N3, the digest and the resume for sync shards, adapters and checkpoints.
The same setup as the entry below (node-a alone, a coordinator from the checkout, two workers with their own homes, SmolLM2-135M from random, two groups, 60 steps, a sync every 10), with one thing added: a relay between the workers and the coordinator that aborts the first connection to carry 40 MB up, and the first to carry 40 MB down.
Job `cf45925ba121`.

| | |
|---|---|
| the upload that was cut | a 142,982,956 byte shard, dropped at 40 MB; the worker logged `sync upload cut at 39978955 of 142982956 bytes ... sending the rest`, and the coordinator `upload checked file=sync-proof-b.safetensors bytes=142982956 resumed_from=39978955` |
| the download that was cut | a stage's slice, dropped at 40 MB; the worker logged `sync transfer cut at 39963489 bytes ... asking for the rest`, and the sync was applied |
| digests | 22 uploads checked by the coordinator before any took its name; every download the workers placed had hashed to the digest it came with, since a worker refuses one that comes with none |
| outer syncs | 5 applied on each group, 0 failed, 0 missed |
| files left half written | none: no `.part` and no `.tmp.` in either home or under the coordinator |
| restarts | 0 |

Before this the same cut cost the group its outer step: an upload had one try, and a download was read whole into memory and written afterwards.

It found one thing: the coordinator reported the cut as `Exception in ASGI application` with a traceback, because the handler let `ClientDisconnect` through.
A cut is the ordinary way a transfer ends on Wi-Fi; it is now one line, `upload cut file=... kept=...`.

What it does not show: a second machine, a real radio, or a checkpoint fetched by a recovering stage (`/resume`), which the tests cover and no job here exercised.
The slice a stage continues is cut again from the global weights for the second request, and the join held, so the slice is the same bytes each time; that was an assumption until this run.

## One machine built the corpus and the other fetched it, in a real job (2026-10-03)

Not an incident: the first run on a GPU of what 2026-10-02 built and only unit-tested.
node-a alone, at home, with node-c out of reach: a coordinator from the checkout on `127.0.0.1:8011`, two workers from a fresh release build with their own homes (`datasets/` and `adapters/` not shared), and a `file:` dataset of this repository's own prose (377 KB, 1,786 lines).
Job `c5de4beb090e`: SmolLM2-135M pre-trained from random, seq 512, batch 2, two groups of one stage, 60 steps, a sync every 10.

| | |
|---|---|
| the corpus | one worker logged `nobody has it; building it for the pool` and then `shared with the pool (211994 bytes)`; the other `another machine is building it; waiting` and then `211994 bytes from the pool` |
| outer syncs | 5 applied on each group, 142,983,572 bytes each (int8), 0 failed, 0 missed |
| checkpoints | uploaded from the open file at steps 19, 39 and 59: 269 MB of weights and 274 MB of optimiser state each time |
| files left half written | none: no `.tmp.` and no `.part` in either home or under the coordinator |
| restarts | 0 |
| held-out loss | 7.43 to 6.87 on one group, 7.53 to 6.74 on the other |
| time waiting at the barrier | 48 s and 52 s of about 80 s: two trainers on one card, and 143 MB each way every ten steps |

What it does not show: two machines.
Both workers were on one disk and one loopback, so nothing here was cut mid-transfer, and resuming by range is still proven only by its tests.
The second worker could not listen for link probes (`47599` was the first's); with one stage per group nothing needed it.

## The dry run's second job: two machines, a thousand steps, nothing touched (2026-10-02)

Job `e7ee6b883b2e`, the first one again with `recompute: block` and `loss_chunk: 128`: two groups of 1.83 GB, node-c's and node-a's, over Wi-Fi (11.1 MB/s measured between them at start), an outer sync every 20 steps.
It finished `done` in 2,580 s with 0 restarts, 0 failed syncs, no group excused and no sync missed, across 49 outer steps.
Both adapters uploaded (36.3 MB in all, assembled from group 0), and the credits settled: 88.8 to node-c for 4,488 micro-batches and 19.4 to node-a for 980.

| | first job, node-c alone | second job, both |
|---|---|---|
| a group needs (planned / peak measured) | 7.85 / 7.63 GB | 1.83 GB / 1.66 and 1.61 GB |
| wall time for 1,000 steps | 455 s | 2,580 s |
| optimiser updates | 1,000 | 5,468 (node-c took 3.6 to 4.9 a step, D35) |
| time in outer syncs | 16 s | 136 s on node-c, 175 s on node-a (about 3 s a sync) |
| held-out loss, step 9 to step 999 | 2.126 to 2.126 | 2.127 to 2.104, lowest 2.097 |

What it shows: the two-machine path holds for a thousand steps with nobody touching it, the planner's 1.83 GB was 10-14% over the measured peak, and a sync of a 1.7B adapter over Wi-Fi costs about three seconds.

What it does not show: that two machines are faster than one.
A step is paced by the slower group, and `recompute: block` costs node-c most of its speed (2.1 s a step against 0.36 s), so the same thousand steps took 5.7 times as long; the pool did about the same number of updates a second (2.1 against 2.2) and spent them on 5.5 times as many updates.
The held-out loss moved by 0.02, on text the model was pretrained on.
A claim of speed-up needs a dataset the model has not seen and a comparison at equal updates, which is not this run.

The intervention log for both jobs is empty: nothing was done to the orchestrator, a worker or a job.
The owner stopped a speech server on node-a's card before the first job, and ran an evaluation of their own on that card (1.3 GB) during the second, which the job shared the card with.

## A route answered 500 from every coordinator the binary started (2026-10-02)

`GET /api/v1/endpoints` imports `psutil` inside the function, and the environment the binary builds for its coordinator (Sprint L, six pinned packages) did not have it.
Nothing failed at start, and the route answered 500 on every call; the worker asks it at every registration, to look for a cable to the orchestrator, treats any failure as "no cable", and so would have sent every heavy transfer over Wi-Fi beside a working cable without a line in any log.
Found while building the join link, which reads the machine's addresses the same way, and reproduced by removing the pin again: twenty checks passed and this one did not.

Fixed: `psutil` is pinned with the rest (`worker/src/coordinator.rs`, held to `uv.lock` by the existing test) and is in the import the runtime is accepted by.
Guarded by a check in `tests/integration/test_coordinator.sh` that asks every route taking no argument once, with the owner's token, and fails on any 5xx: a lazy import of a package the binary did not install is invisible until its route is called.

## Tests that passed alone and failed together (2026-10-02)

Two of the new join tests answered 429 in the full suite: the open routes' rate limiters are module state, and a test elsewhere that exhausts one on purpose left the next file a minute of refusals.
`reset_state()` now clears them with everything else it rebuilds, and invitation codes have their own limiter, so a room typing codes does not use up the attempts of somebody pairing a browser.

## The pilot rehearsal's first morning failed the job (2026-09-30)

Found the same evening, once laptops could join (below): `netns_pilot.py` ran a day of arrivals, a departure with a goodbye, a closed lid, and a night.
- **The job was failed the first morning.** It woke on the anchor alone and resumed from its checkpoint at step 99 of a sync every 10. The trainer counted sync boundaries from where it resumed, so its first sync came ten steps later labelled outer step 10, while the orchestrator still had 9 open; it answered "already closed", the trainer waited for weights that never came, and the dispatcher, which counts boundaries from step 0, did not see a boundary at step 108 and let the 120 s stall clock fail the job. A group admitted mid-run resumes on a boundary, which is why nothing had shown it; a job woken from hibernation resumes from a checkpoint, which need not be one. **Fixed**: `_sync_due` counts from step 0 like everything else; the stages of a group share their resume step, so they still agree.
- **An emptied room took ten minutes to hibernate.** All three machines detached with a goodbye, but the night fell on a sync boundary, and the shield that protects a quiet machine while the orchestrator may be too busy to hear it held the job for the barrier's deadline and more. **Fixed**: the registry remembers a goodbye until the machine registers again, and neither shield applies to a machine that said it was leaving.
- **A closed lid held the room for two barrier deadlines** (616 s here): nothing is averaging while a step waits for a missing group, yet the machine that stopped heartbeating was shielded like one the orchestrator was too busy to hear. **Fixed**: a machine the open step is still waiting for is condemned after 90 s of silence (`BARRIER_QUIET_S`, three heartbeats), its group excused, and the step closes as soon as only excused groups are owed rather than at the deadline.

## A job on one Tier 1 machine never took on a laptop (2026-09-30)

Found rehearsing the pilot in software (`scripts/ops/netns_pilot.py`): one Tier 1 anchor and two Tier 2 laptops, a LoRA job, and after 1,900 steps and ten minutes the laptops had never been given anything to do.
The planner gives one group per Tier 1 machine (D16), and a group joins a running job only at an outer close (D17). A job planned as one group got no `sync_every`, and the trainer skipped every sync while it was the only group even when a job asked for one, so there was never a close and never an admission.
That is the pilot's exact shape, node-c as the anchor and node-a as a laptop: the dry run would have been node-c training alone for a week, with growth, rates and late merges never exercised, and passing.
Also found on the way: nine API tests passed only because another test had left a mock on shared state (fixed, `tests/integration/test_api.py`).
**Fixed** (911ff73, ef7a814): a lone LoRA group syncs by default, its adapter up and back, a few megabytes an interval; the trainer, and the supervisor that builds its command line, both sync whenever `sync_every` is set (each had its own `groups > 1` gate); a lone pre-train stays opt-in, since its sync is a whole model. The rehearsal's first close then admitted a laptop.

## A group that left at a sync boundary was never let go (2026-09-30)

Found by the peer sync's drill (`netns_switch.py --train --drill`): three groups, and one machine's cable pulled right after the first outer step, which is where a machine that leaves is most likely to be, since that is where it waits.
Three defects, the first two in the peer path and the third in every job:
- **A fallback cost two deadlines, and then too little.** A group that never sent its manifest held the peer step for the barrier's 300 s, and the hub barrier after the fallback would have waited 300 s more. Counting the manifests as arrivals fixed that and broke something else: the deadline had passed before anyone uploaded, so the first survivor's upload closed the step over itself alone, and the second survivor was treated as late for a step it had reached on time. **Fixed**: after a manifest timeout, a group with no manifest is dropped at once, and every group that sent one is waited for as usual.
- **The loser of a close race averaged in memory.** The second survivor's upload raced the close, found its shard already moved, and fell to the in-memory route, which cannot read int8: `409 cannot average I8`. **Fixed**: a close that cannot stream checks first whether the step already closed.
- **`_at_a_sync_boundary` never expired.** It reads a stage's last reported step, and a machine that vanished at step 29 of a sync every 10 reports nothing again, so the guard stayed true, the machine was never condemned, and the job never finished with both other groups done. It also counted finished stages, since a 40-step job ends on step 39. **Fixed** (`daemon/scheduler/dispatch.py`): a finished stage is not parked anywhere, and a machine silent at a boundary for longer than the trainer's own sync timeout (600 s) is gone.
After the fixes the same drill closed step 2 over both survivors one deadline after the manifests, excused the lost group 10 minutes later, and finished the job `done`.
By then both survivors had finished, so the job was recovered through the stall path and counted one restart: an excused group is dropped at the next outer close, a group lost in the last interval has none, and its stages kept the job from completing. **Fixed** the same night: completion does not count excused groups (they are dropped and paid as the job completes), and excusing a group finishes the job at once when everyone else already has. The pilot's check counts restarts.

## An old database kept one shard per machine, whatever its kind (2026-09-29)

Found while sizing a week-long pilot: a 135M pre-train's shard directory on node-c grew about 1.5 GB every outer step, 5.7 GB at 60 steps and 10.3 GB at 120, and the finished job then answered `409 no stage has uploaded its adapter yet` although the log shows every upload stored.
**`kind` had been added to `adapters`, `losses` and `resume` as a column, and to their primary keys in SCHEMA**, and `_migrate` can add a column but not change a key.
node-c's database, from 2026-08-25, was still keyed `(job_id, node_id)`, `(job_id, group_id, step)` and `(job_id)`, so every `INSERT OR REPLACE` replaced the one row a machine had:
- a finished job's weights were replaced by its optimiser state, the upload that follows them, and the job reported nothing uploaded;
- a checkpoint never found the one it rotates out, so no checkpoint file was ever deleted;
- a train and an eval loss at the same step replaced each other;
- a frozen resume point's weights and moments were one row, so a recovery on that orchestrator resumed from whichever was written last.
A fresh database, which is what every test and every acceptance on node-a used, was keyed correctly; that is why nothing caught it.
**Fixed** (`Store._rekey`): at open, a table whose key differs from SCHEMA's is rebuilt under the new key and its rows copied, which cannot collide because the key only widens. On a copy of node-c's database: 49 shard rows, 3,400 losses and 33 jobs kept, and a second open finds nothing to do. Rows already overwritten are not recoverable.
Deployed the same night; node-c's orchestrator logged `tables_rekeyed=["losses", "adapters", "resume"]` at startup. Then a 1,000-step two-group 135M pre-train on that database: the shard directory flat at 4.1-5.2 GB from step 79 to step 999 (a current and a previous checkpoint of each kind per machine, plus whatever was in flight), the result downloaded (200, 269 MB), 0 restarts.
A finished job's shards are also never deleted: they are what its result is assembled from when it is downloaded, and nothing expires them. For a single week-long job that is fine; for a pool running many, it is the next retention question.

## A checkpoint upload held every sync up behind it (2026-09-29)

Found timing D34 on hardware: int8 syncs took 5% off a two-group 135M pre-train over Wi-Fi, where they halve the sync's bytes.
**The supervisor uploaded each checkpoint on the thread that reads the trainer's stdout**, against its own comment, and a checkpoint is written on the step a sync falls on (both every 20).
So the `sync` event was not even read until 269 MB of weights and 274 MB of Adam moments had crossed node-a's Wi-Fi, and the barrier waited for all of it; the orchestrator's interval stamps showed node-a's interval holding 48 s of fixed cost against 5.4 s of compute.
**Fixed** (`worker/src/main.rs`, `Checkpoints`): a checkpoint is renamed aside at once (the trainer rewrites the same file in place), held until its sync has finished, uploaded on a thread, and deleted once sent; one still waiting when a newer arrives is dropped, since a recovery reads only the newest and on this link a checkpoint takes longer to send than an interval takes to train. The finished weights wait for any checkpoint in flight, so an older step can never land after them.
The trainer also wrote a checkpoint on the last step and then the finished weights for the same step, a second full upload at the end of every job; the last step's checkpoint is gone.
node-a's run went from about 119 s to 91 s with plain syncs and to 72 s with int8 (D34's table). The copies no longer pile up in `adapters/` either.
**A 60-step, two-group 135M pre-train leaves about 5.7 GB of shards on the orchestrator**, and six of them filled node-c to 1.7 GB free; the orchestrator refused the seventh with 409 rather than running out mid-step, which is the admission check doing its job. Clear shards between runs.

## Known-stale in `daemon/` (documented, not fixed)
`POST /shard` has zero callers - pipeline parallelism is specified, not wired. The `gpu` extra is
never installed in the test image, so the whole ML path has zero automated coverage;
`daemon/models/boundary.py` and `daemon/net/wire.py` are each split so the half that does not need
torch is still unit tested. `allocate_layers()` is the *inference* dispatcher's allocator and is
still called by `dispatcher.plan()`; `daemon/scheduler/topology.py` supersedes it for training but
does not replace it, so it is live code, not an orphan.

`runner.py`'s base64 is not a bug to fix in place: a JSON body cannot carry raw bytes. The tensor
path is `daemon/net/wire.py` over a socket (D7), which measures 33.3% smaller on a real
activation. `POST /shard` stays JSON because it is control, not data.

Fixed in Spike 5: `runner.py` called `layers[i](hidden)` without `position_embeddings`. The real
contract is `position_embeddings`, `position_ids`, `use_cache` and nothing else - a stage rebuilds
all of it from the activation's shape, so only the tensor crosses the wire.
