# The week's dry run: result

**Question.** Does a job submitted on the first day still train on the fifth, through the nights and the arrivals and departures, with no human intervention and no restart (`../design/PILOT.md`, Stage 0)?

**Answer: not yet.** The job trained for five days and was training when it was cancelled, the nights and the arrivals worked, and everyone was paid.
It was also rejected once and failed once, restarted once, and needed two revives by hand and a reboot.
Five rows pass, three fail, and the intervention log, read below, does not pass either.
Every failure has a cause found in the record; four are fixed on `master` or on `claude/backlog-4`, and two are open (W30 and D27 in `../BACKLOG.md`).

The run: job `15955223842d`, LoRA r=16 all-linear on SmolLM2-1.7B at nf4, `seq_len` 1024, `batch` 2, `sync_every` 20, `eval_every` 50, `steps` 99300.
node-c (`gpu-vm`, RTX 5070, a VM) was the coordinator and the Tier 1 anchor; node-a (`tonibirat`, RTX 3060 Laptop, its owner's laptop on home Wi-Fi) was Tier 2.
Submitted 2026-11-01 12:30:57Z on 0.12.7, hotfixed to 0.12.8 on 2026-11-03 and to 0.12.9 on 2026-11-04, cancelled 2026-11-05 10:15:22Z at step 6873.
Each evening both pilot workers were stopped by hand and each morning started again (`scripts/ops/pilot_night.sh`); the Monday morning never ran, so the verdict counts three nights (the owner's word, 2026-11-03).

## Reproduce

On the coordinator's host, after the cancel, from a checkout or a copy (standard library only):

```
python3 scripts/ops/pilot_verdict.py 15955223842d --snapshots ~/.dscp-office-pool/snapshots \
    --audit ~/.dscp-office-pool/logs/audit.jsonl --nights 3 --json verdict.json
```

The rows are in [`../research/pilot-week-2026-11-05.json`](../research/pilot-week-2026-11-05.json).
Everything else below is read from the same audit log, the hourly snapshots, the coordinator's `sessions` table (read-only), and both workers' journals.

## The table

| row | result | the record | why |
|---|---|---|---|
| never failed or rejected, cancelled only at the end | FAIL | rejected 2026-11-03 16:15:37Z, failed 2026-11-05 01:28:34Z | the rejection was D24 (fixed in the 0.12.9 hotfix); the failure was node-c's card (below) |
| still training at the end | PASS | `running` in the last live snapshot | |
| no restart of the run | FAIL | `restarts` 1, on 2026-11-04 08:01:38Z | node-c's card (below) |
| it trained | PASS | 125 held-out points, 2.4757 first, 1.2374 last, 1.3384 worst of the later half | flat from the third day; the corpus was too small (below) |
| 3 nights of an empty pool | PASS | hibernated 4, woke 4 | |
| arrivals and departures | PASS | 27 groups admitted at a boundary, 6 excused | |
| no human intervention | not passed | 26 lines, read below | two hotfixes, two revives and a reboot |
| everyone is paid | PASS | `gpu-vm` and `tonibirat` took part and are settled, 318.9 credits at the cancel | |
| nothing grows without bound | FAIL | shards 0.31 then 0.53 GB; memory 104 then 104 MB | 144 MB of the 0.53 GB were leaked files, both kinds fixed on `master` (below) |

## Where the week went

93.8 hours from the submit to the cancel; the job was `running` for 20.2 of them and reached step 6873, 7% of the `steps` it was sized for at the rate job's 530 steps an hour per group.

| from (UTC) | to | hours | what | steps |
|---|---|---|---|---|
| 11-01 12:31 | 11-01 15:22 | 2.9 | running, both groups | 0 to 1426 |
| 11-01 15:22 | 11-03 07:21 | 40.0 | asleep: the first night and the lost Monday | |
| 11-03 07:21 | 11-03 16:15 | 8.9 | running; a loss-spike rollback loop from 10:57 to the 0.12.8 hotfix at 12:00 | 1420 to 4479 |
| 11-03 16:15 | 11-04 04:32 | 12.3 | rejected by D24 at the evening stop, revived by hand after 0.12.9 | |
| 11-04 04:32 | 11-04 08:01 | 3.5 | running; node-c's card dead from 04:55, node-a alone and waiting at barriers | 4460 to 5080 |
| 11-04 08:01 | 11-04 16:18 | 8.3 | `planned` on node-c's dead card, nothing collecting it | |
| 11-04 16:18 | 11-05 05:19 | 13.0 | asleep, then failed by the start clock at 01:28, revived by hand after the reboot | |
| 11-05 05:19 | 11-05 10:15 | 4.9 | running, both groups | 5080 to 6873 |

Of the four mornings-to-evenings the pool had, about 19.5 hours were lost to defects: the rollback loop (1), the D24 rejection (3.2), node-c's card (11.3) and the failed morning (4).

## What failed, and what fixes it

**The loss-spike rollback loop** (2026-11-03): with the training loss near zero, a spike was any tripling of noise, and a rolled-back stage was told to roll back again; 524 assignments were handed out in two hours.
Fixed in the 0.12.8 hotfix (`de21d79` a spike must also rise a nat, `4c2429e` the rewind loop).

**D24** (2026-11-03 16:15Z): at the evening stop node-a's goodbye was lost to a failing link and node-c's arrived, and an empty room with an outer step open was read as a machine that died; the job was rejected instead of put to sleep.
Fixed in the 0.12.9 hotfix (`31cbb3b`), with the revive route that brought it back.

**node-c's card** (2026-11-04 04:55:14Z): an Xid 154, after which the driver reports "GPU Recovery Action: Reset" and nothing short of a reboot clears it.
The hardware failed; how the software met it is what cost the week:
- The trainer hung inside CUDA right after outer sync 230 and could not be killed: at the evening stop the agent's SIGKILL left it alive, and systemd's own stop timed out with "Failed to kill control group". The agent, blocked on that trainer, never asked for work again, while its heartbeats went on.
- The coordinator read the heartbeats as a working machine: it admitted node-c as a new group at eleven boundaries in a row (05:09 to 07:49Z), none of which was ever collected, and each cost node-a one barrier deadline (up to 471 s waiting). From 05:09 to 07:52 the job moved 420 steps.
- At 07:52 node-a yielded (`fullscreen`, its owner's use, which is not an intervention), the job's only reporting stage went quiet, and the stall clock restarted the job onto node-c alone: `restarts` 1.
- That plan was never collected either, and a plan nobody fetched has no clock: the job sat `planned` for 8 h 17 min with node-a idle beside it.
- The next morning node-c's fresh trainer refused CUDA, the refusal was never reported, the assignment was handed out 95 times in ten minutes, and the start clock failed the job.

On `claude/backlog-4` (W28, D26, W29, awaiting round 7): the refusal is reported as the machine's fault; a woken plan that nobody trained on is planned around the machine or sleeps instead of failing; and the agent reads the driver's recovery action every 30 s and steps aside (`gpu-unusable`) when it is set, which stops the trainer and keeps the machine out of every plan.
That covers this card.
It does not cover a hang the driver does not report, and two defects remain open from it: **W30**, a trainer that survives SIGKILL leaves its agent blocked and still offered to the pool; **D27**, a plan or an admitted group that a live machine never collects is never timed, so the coordinator waits on it forever.

**The leaks** behind the growth row: of the 0.53 GB, 144 MB were files from 2026-11-03 that no row pointed at, an adapter and three optimiser states refused after they landed, and a 17.5 MB `.part` of an upload abandoned at the evening stop.
Fixed on `master`: `464e9ad` (a refused checkpoint is not left on disk) and `07ab558` (an abandoned upload's part expires).
Without them the directory is 349 MB against the first quarter's 310 MB, 1.12x, inside the row's 1.5x.

**The corpus.** The job trained on the 2 MB corpus the checks used, 428 windows of 1024 tokens; node-a's lease on 2026-11-03 was already epoch 44.
The training loss went to 0.005 to 0.07 while the held-out loss settled at 1.18 to 1.24 from the third day, so the second half of the week measured endurance, not learning, and the near-zero training loss is what made the spike detector fire on noise.
The next run needs a corpus larger than the tokens the week will train on: about 14 M per group at this week's pace, 200 M at the `steps` it was sized for.

**Also seen, not a failure:** five worker tokens refused during the 0.12.8 restart (node-a re-registered on its own); 18 progress posts partly applied, each after a link drop, which look like a resent batch's duplicates and were not investigated further.

## The open questions

**O9, the morning rehydration.** 13 arrivals of node-a with a clean record: the 18 MB adapter fetched in a median 94 s (53 to 207), the first step a median 107 s after the assignment.
The link set that: node-a and node-c reach each other through Tailscale's relay (`blr`, a hard NAT on node-a), not directly, and 20 MB from node-c to node-a took 74 s (0.27 MB/s) on 2026-11-05.
At that rate HTTP from one coordinator is enough for a LoRA adapter, minutes, and not for pre-training: a 2 GB checkpoint is two hours, not the register's 25 minutes at 26.6 MB/s.
Whether the two machines can be made to talk directly is the owner's call and the first thing to settle before the next run (`tailscale ping` names the path).

**O10, the duty cycle and how sessions end.** From the `sessions` table, merging each `rejoined` chain into one presence: node-c present 35.5 h and node-a 34.0 h of the 93.8; node-a in 27 presences, median 0.8 h, of which 20 ended `timed_out`, 4 `restart` and 3 `shutdown`.
That measures the nights the script made and a relayed link that dropped heartbeats, not people: it is not yet O10's answer, which needs Stage 1's participants.
The hourly snapshots cannot answer it either: they hold the latest 200 sessions, and a session that leaves that window keeps the last copy a snapshot saw.

**D35 under churn.** The rates were retuned 9 times; node-c's sat at the cap of 8.0 except at four closes (7.61, 7.49, 5.95, 3.16), with 522 ms an update against node-a's 1418 to 1658.
The cap binds because node-a's interval is mostly its link: each close moves its sync (10.7 MB each way), its adapter (18 MB) and its optimiser state (36 MB) through 0.27 MB/s.
So the barrier dominated: node-a waited a median 164 s at each of 219 syncs (11.6 h), node-c a median 88 s at each of 319 (8.2 h), against about 83 s of computing per interval.
Sensible rates, and a link they cannot hide.
A8, sending a checkpoint at most every ten minutes, was aimed at it and is not merged: on a link shaped like this one it beat `master` by 5.2 points against `master`'s own spread of 5.7 (`../reference/SESSION_LOG.md`).
A direct path between the two machines is the larger lever ([`../research/RELAYED_MACHINE.md`](../research/RELAYED_MACHINE.md)).

**D33's staleness bound.** Six late syncs kept for the next close, five applied (staleness 1, weight 0.5743, cosine 0.0003 to 0.1366 against where the others went), one refused (cosine -0.004, node-c's group, right after the 0.12.8 restart).
None past the bound of four; the late pseudo-gradients were nearly orthogonal to the others', which on a memorised corpus says little about a real one.

**Memory.** The coordinator's resident memory stayed between 85 and 130 MB all week.

## The intervention log, as it was

`~/.dscp-office-pool/interventions.log` on node-c; the last two lines are after the verdict.

```
2026-11-01T12:30:57Z claude: week job 15955223842d submitted, steps 99300 (rate job 5e645ec17161: 530 steps an hour per group)
2026-11-01T15:22:04Z claude: night: stopped node-a's pilot worker, the laptop's evening departure
2026-11-01T15:22:13Z claude: night: stopped node-c's pilot worker, the pool is empty until morning
2026-11-03T07:21:22Z claude: morning: started node-c's pilot worker, the anchor
2026-11-03T07:51:24Z claude: morning: started node-a's pilot worker, the laptop's arrival
2026-11-03T12:00:11Z claude: hotfix 0.12.8 on the owner's word (v0.12.7 + de21d79 spike floor + 4c2429e rewind loop): both groups had been stuck in a rollback loop since 16:42 NPT; node-c coordinator and agent upgraded and restarted
2026-11-03T12:00:39Z claude: hotfix 0.12.8: node-a binary upgraded in place and its pilot worker restarted
2026-11-03T16:13:09Z tonibirat: night: stopped node-a's pilot worker, the laptop's evening departure
2026-11-03T16:13:23Z tonibirat: night: stopped node-c's pilot worker, the pool is empty until morning
2026-11-04T01:18:28Z tonibirat: morning: started node-c's pilot worker, the anchor
2026-11-04T01:48:31Z tonibirat: morning: started node-a's pilot worker, the laptop's arrival
2026-11-04T04:30:06Z claude: hotfix 0.12.9 on the owner's word (0.12.8 + D24 + revive route): node-c coordinator upgraded and restarted; the week's job was rejected 2026-11-03T16:15:37Z by D24
2026-11-04T04:30:31Z claude: hotfix 0.12.9: node-c agent upgraded and its pilot worker restarted
2026-11-04T04:32:22Z claude: hotfix 0.12.9: node-a binary upgraded in place and its pilot worker restarted
2026-11-04T04:32:43Z claude: revived 15955223842d at its frozen resume point 4460 (POST /jobs/{id}/revive, 0.12.9), on the owner's word
2026-11-04T16:16:15Z tonibirat: night: stopped node-a's pilot worker, the laptop's evening departure
2026-11-04T16:17:49Z tonibirat: night: stopped node-c's pilot worker, the pool is empty until morning
2026-11-05T01:18:14Z tonibirat: morning: started node-c's pilot worker, the anchor
2026-11-05T01:48:16Z tonibirat: morning: started node-a's pilot worker, the laptop's arrival
2026-11-05T04:08:57Z tonibirat: rebooted node-c: its GPU needed a reset (Xid 154 since 2026-11-04T04:55Z), job 15955223842d failed on it
2026-11-05T04:09:12Z tonibirat: rebooted node-c: its GPU needed a reset (Xid 154 since 2026-11-04T04:55Z), job 15955223842d failed on it
2026-11-05T05:19:10Z claude: on the owner's word: revive 15955223842d at 5080 after node-c's card reset (job failed on its start clock at 01:28:34Z); coordinator stopped, job row set failed->rejected (database backed up first), coordinator started, then POST /jobs/15955223842d/revive
2026-11-05T10:15:22Z claude: planned end of the week (design/PILOT.md, Thursday 2026-11-05 16:00 +0545): cancel job 15955223842d, the one planned intervention; the verdict follows with --nights 3
2026-11-05T10:18:04Z claude: end of the week: stopped both pilot workers (node-a, node-c) after the verdict; node-c dscp-worker.service left stopped for its owner
2026-11-05T11:59:04Z claude: on the owner's word: started node-c dscp-worker.service again, the standing pool's worker stopped for the week
```

The submit, the nights, the mornings and the cancel are the week as planned.
The 0.12.8 hotfix was a planned exception, made on the owner's word.
Everything else is an intervention the claim does not allow: the 0.12.9 hotfix, the two revives, and node-c's reboot, which was the card's and not the software's, but which a person had to do.

## What next

The reason is the next sprint, as `../design/PILOT.md` says:
1. Round 7 for `claude/backlog-4`, then W30 and D27, each red first.
2. 0.12.10 to the pilot pool, which carries the leaks' fixes and all of the above.
3. The dry run again on it, with a corpus larger than the week, and the two machines' path checked for a direct link before the first day.
