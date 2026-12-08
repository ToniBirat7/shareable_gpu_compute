# The week-long pilot

**A plan, not a result.** Written 2026-09-29, when every sprint of v2.0 had been accepted on node-a and node-c but no run had lasted longer than a few minutes.
Stage 0's first week, 2026-11-01 to 11-05, did not pass: [`../spikes/PILOT_DRY_RUN_RESULTS.md`](../spikes/PILOT_DRY_RUN_RESULTS.md).
It says how v2.0's one acceptance test is run, what is recorded, and what decides pass or fail, so that the week is spent watching rather than improvising.

## What it has to show

The sentence in [`../ROADMAP.md`](../ROADMAP.md) is the test:

> **A job submitted on Monday morning is still training on Friday afternoon**, having been through four nights of an empty pool and an arbitrary number of arrivals and departures, with no human intervention and no restart of the run.

**The days are any five, not Monday to Friday** (the owner's word 2026-11-01): the week starts when the job is submitted and ends at 16:00 on the fifth day, after four nights.
Both machines stay on day and night, and only load shedding turns one off, so a night is made rather than waited for: each evening both pilot workers stop, and each morning they start again (step 6).
Below, *Monday* is the first day and *Friday* the fifth.

Each clause becomes something checked from the orchestrator's own record, not from anyone's memory of the week:

| clause | passes when | read from |
|---|---|---|
| still training on Friday afternoon | the job is `running`, `draining` or `hibernating` at Friday 16:00, never `failed`, `rejected` or `cancelled` | `GET /api/v1/jobs/{id}`, the `dscp.audit` job state lines |
| no restart of the run | `restarts` is 0 on Friday; hibernating and waking do not count (Sprint A) | the same |
| it trained | held-out loss on Friday is below Monday's first evaluation, and the curve has no reset to its starting value | the job's `eval_losses` |
| four nights of an empty pool | four `hibernating` to `planned` transitions, one each morning, with no human action between | the audit log |
| arrivals and departures | at least one group admitted at a boundary and one excused, on some day | `group admitted` and `excused` audit lines |
| no human intervention | nothing in the intervention log below except what a participant does with their own machine | the log kept during the week |

Two more, because a week that passes the sentence while breaking these has not passed:
- **Everyone is paid.** Every device with a participation record has a settled ledger entry for the job, and no balance goes down that is not a spend (`GET /devices/{id}/credits`, D22).
- **Nothing grows without bound.** The orchestrator's disk use for the job is flat from the second day, within one checkpoint's size, and its resident memory is flat too.

## Why a dry run first, on two machines

The second clause of "Nothing grows without bound" failed the first time it was measured, on 2026-09-29: a 135M pre-train's shards on node-c grew 1.5 GB every outer step, and the job's result was then reported as never uploaded.
The cause was a database older than its schema (`../reference/INCIDENTS.md`, 918217b), and nothing short of a long run on a long-lived database would have shown it.
Five days on the two machines we have is the cheapest way to find the next one of those before ten people's laptops are involved.

**Before either, the rehearsal** (`scripts/ops/netns_pilot.py`, about 25 minutes on node-a): three namespaced machines on Wi-Fi-rate links, a Tier 1 anchor and two laptops, a LoRA job, and two compressed days of a laptop going home and coming back, a lid closing, and a night; then this table, from the orchestrator's own record.
Its first runs on 2026-09-30 found eight defects, each of which would have failed the dry run: laptops never joined a job on one anchor, the job was failed on its first morning, a lid held the room for ten minutes, the night took ten minutes to begin, a laptop was paid for work it never did and another for nothing, a paid stage would have been paid again after a restart, and every night left a set of checkpoint files behind (`../reference/INCIDENTS.md`). After the fixes every check passes (`../research/pilot-rehearsal-2026-09-30.json`). Run it again after any change to the scheduler, the barrier or the credits.
**Extended on 2026-10-01** with what the day before the dry run actually saw, machines that step aside (D18) while staying connected: a 20 s pause, a laptop aside for 150 s, and the anchor aside for 150 s while the laptops train on (about 25 minutes in all now).
Those held, and the run found two more defects: a room that said goodbye one group at a time was rejected instead of put to sleep, and the orchestrator's memory grew with every group that joined, 108 to 150 MB in two compressed days (`../reference/INCIDENTS.md`).
Both are fixed and all eleven checks pass (`../research/pilot-rehearsal-2026-10-01.json`); memory now stays between 74 and 89 MB across both days, and it is still the number to read from the hourly snapshots in the real week.
**Run again on 2026-10-14 at 0.12.3**, eleven releases later and the week before the dry run: all eleven checks pass (`../research/pilot-rehearsal-2026-10-14.json`), 48 outer steps, no restart, memory between 73 and 97 MB, the shard directory never above 137 MB.

**Stage 0, dry run.** node-c as the orchestrator and the Tier 1 anchor (D16), node-a as a Tier 2 laptop used normally by its owner, who games and works on it; it stays on, so it leaves only each evening, when its pilot worker is stopped (step 6), or when load shedding cuts its power.
Five days, same job and same checks as the real thing.
Passes when the table above passes; the pilot does not start until it has.

**Stage 1, the pilot.** Five to ten devices, of which at least one Tier 1 machine is up every working day, since without an anchor nothing is admitted (D16).
Same job shape, a fresh job, the same checks.

## The job

**LoRA on SmolLM2-1.7B at nf4**, all-linear r=16: D21's fine-tuning workload, and the one whose int8 boundaries were measured lossless on this pool (2.3788 against 2.3787 plain, 2026-09-28, on node-c at 4 and 6 stages).
**Submit it with `recompute: block` and `loss_chunk: 128`**, at `seq_len` 1024 and `batch` 2.
With those the planner puts it on a 6 GB laptop as a group of its own: 1.83 GB at seq 1024 and 1.45 GB at 512, asked on 2026-09-30 with node-a's free memory (its LoRA estimates have run within 3-5% of measured, 3.92 against 4.04 GB at 7B).
Without them a group needs 7.85 GB, no 6 GB laptop can hold one, and the job runs on the anchor alone: the dry run's first job did exactly that on 2026-10-02 (`reference/INCIDENTS.md`), and measured 7.63 GB against the 7.85 planned.
node-c holds the weights (`~/.dscp/models/SmolLM2-1.7B`, read 2026-11-01); a machine without them fetches them before it can take a stage.
Defaults for everything the defaults now get right: int8 boundaries (D32), int8 syncs (D34), rates on (D35), and an outer sync even while node-c's is the only group, since a laptop can only join at one (fixed 2026-09-30: before, a job on one Tier 1 anchor never took on a laptop at all).
`eval_every` a few times an interval, so the held-out curve has hundreds of points by Friday.
**A corpus larger than the week trains on.** The first week used the 2 MB corpus the checks use, 428 windows, and was at epoch 44 by its third day: the training loss went to near zero, the held-out curve went flat, and the spike detector fired on noise (`../spikes/PILOT_DRY_RUN_RESULTS.md`). At about 2,000 tokens a step per group, a week at the rate job's pace is tens of millions of tokens per group; the corpus has to hold that many without repeating.

**Its length is set from the dry run's first day, not guessed.** A job that finishes on Wednesday proves nothing about Friday.
Measure steps per hour of participation on the first day, and set `steps` to about twice what the week at that rate would reach; cancel it on the fifth day after the checks, which is the one planned intervention.

**Not a pre-train, the first time.** A two-group 135M pre-train moves about 1.1 GB per machine per outer step over Wi-Fi (the int8 sync both ways and a checkpoint of weights and moments), and its steady state on the orchestrator has not been measured since 918217b; it is the stress variant once the fine-tune has passed, not the first attempt.

## Before the first day

Each of these is something the dry run would otherwise spend its first day discovering:

1. ~~918217b deployed and a 1,000-step run measured.~~ **Done 2026-09-29**: node-c's tables rebuilt at startup; a two-group 135M pre-train held its shard directory at 4.1-5.2 GB from step 79 to step 999, and its result downloaded.
2. **Both ends run as services.** The orchestrator as `packaging/systemd/dscp-orchestrator.service` and every Tier 1 worker as `dscp-worker@.service`, a Tier 2 laptop as the user unit `dscp-worker.service` (`../reference/DEPLOYMENT.md`). A worker started from a shell exited with that shell on 2026-09-29 and stayed listed as registered.
3. **Authentication on.** `DSCP_ENROLMENT_SECRET` and `DSCP_OPERATOR_TOKEN` set (`../reference/API.md`, *Authentication*); `/health` says every endpoint is open until they are.
4. **A nightly copy of the database**: `python3 scripts/ops/backup_db.py ~/.dscp/data/orchestrator.db BACKUPS --keep 7` on the orchestrator's host, scheduled by `packaging/systemd/dscp-backup.timer` (03:00, and at boot if it was missed). It uses SQLite's backup API rather than `cp`, because the database is in WAL mode and a copied file can miss the last transactions, and checks the copy before pruning. The orchestrator is the one coordinator (D26), so its database is the only record of the week.
5. **Disk on the orchestrator host**: at least three times the steady state the 1,000-step run measured, free. The admission check refuses a job past 80% of free space and is right to; it does not watch a running job.
6. **Linux only.** There is no Windows or macOS worker (O13), so every participant needs a Linux laptop or a lab machine. That decides who can be asked.
7. **A direct path between the machines.** `tailscale ping <peer>` names the path; the first week's went through the relay (`blr`, a hard NAT on node-a) at 0.27 MB/s, which made each outer step's transfers longer than its training and set most of the barrier waits. A relayed machine can take part, and what it costs is measured, not assumed (`../research/RELAYED_MACHINE.md`).

## The first day, on the pilot pool

Written 2026-10-14 for the pool the owner chose that day: the 0.12.3 binary over Tailscale, with its own units, beside the standing pool and not replacing it (`../reference/SESSION_LOG.md`, step 0.3).
Read once that day: every unit active with no restart, authentication enforced, an hourly snapshot and a 03:30 backup already written, 25 GB free on node-c.
Each command runs on the machine named, as its user; `op` is `python3 ~/.dscp-office-pool/op.py` on node-c, which sends the operator token, and every path it takes starts with `/api/v1`.

1. **node-c's card is free.** nepali (`serve.py`) is stopped by node-c's owner, never by us. Check it, on node-c: `nvidia-smi --query-compute-apps=pid --format=csv,noheader` prints nothing.
   Nothing brings it back: `crontab -l` and `systemctl --user list-timers` on node-c show no watchdog for it (its `run_server.sh --watch` restarted it within 5 minutes on 2026-10-30, until its owner commented the line out).
   Each machine's `DSCP_HOME` can be written: on a btrfs root, `btrfs filesystem usage /` shows at least a few GiB *Device unallocated* (node-a's showed 1 MiB on 2026-10-30, and its trainer died on metadata with 17 GB shown free).
2. **The pilot workers take the port.** Two workers on one machine share one block of ports, and only the first to start listens on 47599. On both machines: `systemctl --user stop dscp-worker.service`, then `systemctl --user restart dscp-pilot-worker.service`.
3. **Both are in the pool.** `op GET /api/v1/workers` answers `"count":2`, `"dispatchable":2` and `"unmeasured_links":0` within a minute or two. Every machine runs 0.12.8 from 2026-11-03 17:45, the hotfix for the rollback loop (`../reference/SESSION_LOG.md`), and before that 0.12.7 (the owner's word 2026-11-01: the week proves the version that ships, with a sync upload sent again when the coordinator missed it, `disk-low` when the trainer runs out of disk, a damaged dataset fetched again, and the finished-job evaluation): `~/dscp-office-bin/coord/dscp-worker version` on node-c and `~/dscp-office-bin/dscp-worker version` on both (an agent aligns to its coordinator's version when it starts).
4. **Measure the rate, which also rehearses.** No route changes a running job's `steps`, so the week's length is measured by a job of its own before the week's job exists. Submit `~/.dscp-office-pool/pilot-job.json` with `steps` 200: `op POST /api/v1/jobs "$(python3 -c 'import json,sys; j=json.load(open(sys.argv[1])); j["steps"]=200; print(json.dumps(j))' ~/.dscp-office-pool/pilot-job.json)"`.
   It may well finish within the hour (2026-10-30: two groups, 200 steps in under 30 minutes), so the rate is read from its record, not from two readings an hour apart.
   Per machine: its group's last `step` in `progress.stages` of `op GET /api/v1/jobs/<id>`, over its seconds in the job, `left_at - joined_at` from `op GET /api/v1/jobs/<id>/participants` (node-a 2026-10-30: 180 steps in 1741 s, 372 an hour).
   The first held-out value, the hourly snapshot with the job in it and a sync are the rehearsal's checks.
   If it is still running when the rate is read, `op DELETE "/api/v1/jobs/<id>?reason=rehearsal"`.
5. **Set the length and submit the week's job.** `steps` = 2 x (steps per hour) x the hours from now to 16:00 on the fifth day, written into `pilot-job.json`; then `op POST /api/v1/jobs "$(cat ~/.dscp-office-pool/pilot-job.json)"`, and its id into the intervention log as its first line.
6. **Every night, an empty pool, by hand** (the owner's word 2026-11-01; it replaces 2026-10-31's one night).
   Each evening at about 22:00 NPT `bash scripts/ops/pilot_night.sh evening` on node-a: node-a's pilot worker stops (its group is excused), then node-c's, so the pool empties and the job hibernates.
   Each morning at about 07:00 `bash scripts/ops/pilot_night.sh morning`: node-c's worker starts and the job is planned on it, and node-a's starts 30 minutes later and is admitted at an outer sync, which is the *arrivals and departures* row.
   Only the workers go; the coordinator stays up on node-c, since it is what records the job hibernating and planned again. The script writes each act into the intervention log, and the verdict runs with `--nights 3` (the owner's word 2026-11-03: Monday's morning never ran, so three nights are possible, Sunday, Tuesday and Wednesday).
   Nothing schedules it: node-a runs nothing of the project on a timer, so whoever is at node-a runs it, and a missed evening is a night fewer, written in the log, not made up later.
   Load shedding is not an intervention: a machine that loses power has left, as a closed lid would. Starting its pilot worker again when the power is back is its owner's act; it is a line in the log all the same.
**node-a is Tier 2 in the pilot pool**, the owner's word 2026-10-14, as Stage 0 has it: rejoined with a contributor invitation (`coordinator invite` without `--anchor`, then `join <code> --at 100.110.244.74`), keeping its key, its name and the pool's term.
Planned offline that day with both machines' free memory, the job starts on node-c alone and node-a joins at an outer sync, which is the path the *arrivals and departures* row is about; at Tier 1 it would have started as two groups.

7. **The intervention log** is `~/.dscp-office-pool/interventions.log` on node-c, one line per act: when, who, what, why. Everything before the week's job is submitted is not an intervention.
   It starts empty for the week: before step 5, `mv interventions.log interventions-2026-10-30.log` (the short run's, whose verdict is already in `research/`), so the week's job id is really its first line.

On Thursday 2026-11-05 at 16:00 (the week as run): cancel the job, the one planned intervention besides the nights and the 0.12.8 hotfix, and then read the table from the record: `python3 scripts/ops/pilot_verdict.py <job> --snapshots ~/.dscp-office-pool/snapshots --audit ~/.dscp-office-pool/logs/audit.jsonl --nights 3 --json verdict.json` on node-c, from a checkout or a copy (it is standard library only).
It is after the cancel because the cancel settles the credit; the state, the curve, the shards and the memory are read from the last snapshots with the job live.
"Flat" is read as the median of the first quarter of the snapshots taken while the job trained against the median of the last quarter, not the end of the first wall-clock day against the last sample: this week's first day was a night asleep (`../reference/INCIDENTS.md`, 2026-11-03).
Every row but the intervention log is decided there, with its numbers.
Then, on both machines `systemctl --user stop dscp-pilot-worker.service` and `systemctl --user start dscp-worker.service`, which gives the standing pool its port back.

## During the week

**One snapshot a day, and at every morning wake**, written to a dated file, read-only against the orchestrator:
the job (state, step, restarts, rates, the last held-out value), `/sessions` (who was present and for how long), `/dispatcher`, `/health`, disk free and the job's shard directory size on the orchestrator host, and the orchestrator's resident memory.
`python3 scripts/ops/pilot_snapshot.py --out SNAPSHOTS` on the orchestrator's host takes one of every unfinished job and prints a line each; it only reads, and sends `DSCP_OPERATOR_TOKEN` when set. `packaging/systemd/dscp-snapshot.timer` runs it hourly, which catches each morning's wake without anyone watching for it.

**The intervention log.** Every time anyone does anything to the orchestrator, a worker or the job, one line: when, who, what, why.
A participant pausing, closing a lid or going home is not an intervention; restarting a process, editing the database or resubmitting is.
An empty log is the claim; a log with entries is still worth more than the claim without one.

**Stop conditions**, each ending the stage early with the reason recorded:
- the job `failed` or `rejected`: the week's answer is no, and the audit log says why;
- orchestrator disk under 10% free and still falling;
- any participant's machine misbehaving because of the worker (GPU held after a pause, a guard that did not yield, D18): their machine matters more than the run.

## What the week also answers

Measured for free by a week of real use, and each is an open question in [`../research/RESEARCH_REGISTER.md`](../research/RESEARCH_REGISTER.md):
- **O10**, the real duty cycle and how sessions end: `/sessions` over five days is the first data this project has had that was not assumed.
- **O9**, the morning rehydration: from each morning's first attach to the first step, how long the pool takes to pull the checkpoint over the campus network.
- **D35 under churn**: whether rates retuned from each close stay sensible when the groups change every few hours.
- **D33's staleness bound in practice**: how many late merges a week of real departures produces, and whether any is refused.

## After

A result document beside the spikes', with the table above filled in from the snapshots (`pilot_verdict.py --json`), the intervention log as it was, and each open question's number.
If it passed, the ROADMAP's v2.0 test is ticked with a link to it; if it did not, the reason becomes the next sprint.
