# DSCP API Surface

Two surfaces live in one process, and the difference matters more than the length of either.

**`/api/v1` is the training system** - 86 served routes across 77 OpenAPI paths (`tests/integration/test_route_owners.py`) that the worker, the dashboard and the CLI
actually build against. Everything after this table.

**The unprefixed endpoints are the inference era**, kept because they still run and still have
tests, and superseded by the above for anything to do with training. They are listed at the
bottom, under a heading that says so. Until 2026-08-31 this document was that list and nothing
else: 56 inference endpoints, and not one of the 22 the system was actually using.

## `/api/v1` at a glance

| | |
|---|---|
| `POST /workers/register`, `/heartbeat`, `/link` | join the pool, stay in it, report a measured hop |
| `GET /workers`, `DELETE /workers/{id}` | who is here, every interface each advertised, and evict |
| `GET /workers/{id}/probe-targets` | which peers an idle worker should measure its link to, with every address to try (D28) |
| `POST /workers/unreached` | a probe found no path to that peer: the pair is closed in that direction on every boundary port until a probe gets through (S11) |
| `POST /workers/{id}/reachable` | the machine asks to be dialled back on ports it is listening on, and is told which answered (Sprint O) |
| `GET /workers/links` | every measured link, which address and kind of path carried it, and the wired islands |
| `GET /endpoints` | every address the orchestrator answers on, so a worker on a cable to it can send the heavy transfers there |
| `GET /workers/{id}/assignment` | what this worker should run. Polled, never pushed (D9) |
| `POST /jobs`, `GET /jobs`, `GET /jobs/{id}` | submit and inspect; `mode: "generate"` serves prompts and returns text in `progress.outputs` |
| `DELETE /jobs/{id}` | cancel; idempotent, and it settles what was earned |
| `DELETE /jobs/{id}/files` | delete an ended job's files now, a finished one's model too (D119) |
| `POST /jobs/plan` | a dry run: the split a submission would get, or why not, keeping nothing (F8) |
| `GET /jobs/{id}/timeline` | each change of the job's state, when, by whom and why (F2) |
| `POST /jobs/{id}/progress` | a worker forwards what its trainer said |
| `GET /events` | live `job_progress` events, including the reporting group's `throughput` |
| `GET /jobs/{id}/credits`, `GET /credits`, `GET /credits/{node}` | D14 settlement, **in FLOPs** |
| `POST/GET /jobs/{id}/adapter`, `/adapter/config`, `/resume` | the artefact, and the checkpoint |
| `POST /datasets`, `GET /datasets`, `GET /datasets/{id}` | the corpus a job trains on |
| `GET /corpora/{key}.bin`, `PUT /corpora/{key}.bin` | a built (tokenised) corpus, made by one machine and fetched by the rest (D37) |
| `GET /corpora/{key}.bin/span` | the windows a machine is leased, cut out of the corpus, instead of the corpus (D25) |
| `GET /replica`, `GET /replica/roster`, `GET /replica/files`, `GET /replica/files/{job}/{name}` | the pool's state as a file, numbered, and the files its rows name, for a machine that may have to stand in (D37) |
| `GET /pool`, `POST /pool/prove`, `GET /pool/claim` | which pool this is and at which term, a signature over a caller's nonce that shows it holds the pool's key (D36), and what a machine in the pool's place shows instead (D37) |
| `POST /invites`, `POST /invites/claim` | the owner makes a join link and a short code; a code is turned back into its link |
| `GET /invites`, `DELETE /invites/{id}` | the invitations handed out, and taking one back (F6) |
| `POST /devices/enrol`, `/devices/challenge`, `/devices/resume` | a machine's key: first contact, and coming back by signature (D24) |
| `POST /devices/{id}/tier` | the owner makes a machine an anchor, or stops it being one |
| `POST`, `DELETE /devices/{id}/refuse` | the owner puts a machine out for good, or lets it back |
| `GET /health`, `GET /metrics`, `/metrics/prometheus` | 503 when wedged; training counters |
| `GET /dispatcher`, `POST /dispatcher/tick` | the watching loop |

`GET /api/v1/jobs` lists every job with `listed: true`: each curve in `progress.losses` and `progress.eval_losses` is thinned to at most 48 points, its first and last kept, and `progress.outputs` is left out (D12).
The whole curve and the answers are on `GET /api/v1/jobs/{id}`.

`GET /api/v1/jobs/{id}` includes `progress.groups[<id>].throughput` with `steps_s`, `samples_s`, and `tokens_s`, or `null` until every stage in that group has reported the same step.
`job_progress` events carry that group's same `throughput` beside `group_id`.
Each rate is the median, over the last nine steps every stage of the group reported, of that step's own rate: its slowest stage's time, and for samples and tokens the updates it made (D35). A rate that would not be finite is `null`.

There are **two credit systems in this process, in different units.** `/api/v1/credits` is D14:
FLOPs of finished work, and the authority for anything the pool owes. `/credits` without the
prefix is inference-era accrual in GPU-seconds, which D14 explicitly rejects for training because
a node that joins a group and leaves mid-step has negative value. Both responses now say which
they are in a `unit` field, because a number that means one thing and reads like another is worse
than a missing one.

In `GET /api/v1/credits`, `net` sums the entries of jobs with a submitter, and anything but zero means an entry lost its counterpart.
A job nobody submitted pays the pool and bills no one (D22), so its credit is `unbilled`, apart from the net.

From the command line: `dscp jobs`, `dscp job <id>`, `dscp workers`, `dscp pool-credits`.

## Why a machine has no work (F20)

Each machine in `GET /api/v1/workers` carries `idle_reason`: null while it holds a stage or is evaluating a finished job, otherwise one code.

| `idle_reason` | when |
|---|---|
| `paused` | its owner paused it (`yield_reason` includes `paused`) |
| `stepped-aside` | a guard fired: on battery, running hot, full screen, a busy GPU (`yield_reason` says which) |
| `unwell` | not offered work for its health: suspect, draining or unheard of |
| `no-job` | nothing is running or waiting in the pool |
| `too-little-memory` | its usable memory (free less the 0.7 GB the planner reserves) is below the smallest stage of every job running or planned |
| `standing-by` | a running training job takes new machines at its next outer sync (D17), or a job waits to be placed or woken |
| `excluded` | jobs run without it and will not grow to it, as a served model does not |

Read off the jobs as they stand; nothing is decided by asking.
The codes are `jobs.IDLE_REASONS`; a page shows a code it does not know as it came.

## A dry run (F8)

    POST /api/v1/jobs/plan      (the operator token; the body of POST /jobs)

    {"fits": true, "reason": "", "problem": null, "credits": 0.412,
     "warnings": [],
     "plan": {"groups": 2, "stages_per_group": 1, "activation_bytes": 2097152,
              "slowest_boundary_seconds": null,
              "assignments": [{"group": 0, "stages": [{"node_id": "lab-a", "layers": [0, 36],
                "holds_embedding": true, "holds_head": true, "bytes_required": 6012954214}]}, ...]}}

    {"fits": false, "reason": "no Tier 1 machine is online to anchor the job",
     "problem": {"code": "job-needs-lab", "kind": "...", "sentence": "...", "remedy": "..."},
     "plan": null, "warnings": [], "credits": null}

What `POST /jobs` would decide with that body now, through the same admission, credit floor, planner, Tier 1 fallback and disk check, and none of it kept: no job, no audit line, nothing on any page.
A refusal says what the submission's would, word for word, so a job that would not fit leaves no rejected job behind.
`plan` is shaped as a job's `plan`; `credits` is D22's estimate on the Tier 1 plan admission checks a balance against, null when there is none.
200 whether or not it fits; 422 for what a submission refuses before planning.
The pool can change between a dry run and the submission; the submission's answer is the one that counts.

## A job's timeline (F2)

    GET /api/v1/jobs/{job_id}/timeline      (open, as the job is)

    {"job_id": "3f1c9a0b7d2e", "events": [
      {"at": 1793788943.22, "was": "new", "kind": "queued", "by": "operator", "why": ""},
      {"at": 1793788943.23, "was": "queued", "kind": "admitted", "by": "dispatcher",
       "why": "anchored on 2 Tier 1 machines"},
      {"at": 1793788943.24, "was": "admitted", "kind": "planned", "by": "dispatcher", "why": "..."},
      {"at": 1793789011.80, "was": "planned", "kind": "running", "by": "lab-a", "why": "..."},
      {"at": 1793792400.00, "was": "running", "kind": "cancelled", "by": "operator",
       "why": "wrong dataset"}]}

One event per change of state, oldest first.
`kind` is the state entered and `was` the state left (`new` for the first): a wake reads as `was: hibernating`, a recovery as `was: running` into `admitted`.
`by` is `operator` (submit, cancel, revive), the node whose report made the change (a stage's first step, a failure, the end), or `dispatcher` for everything its loop and planner decide.
`why` is the job's reason as it stood.
Kept in the store's `job_events`, the same record as the `dscp.audit` channel's `job state changed` lines, which now carry `by` too; a job older than the table has no events.
The job itself carries `submitted_at` (wall clock, the store's `created_at`) and `submitter`, the credit account it was submitted for, `null` for an anonymous job (F10).

## The invitations handed out (F6)

    GET /api/v1/invites                  (the operator token)

    {"invites": [{"id": "9c41d07ab25e33f0", "tier": 2, "code_hint": "GPU-7X2K",
                  "created_at": 1793788943.2, "expires_at": 1793875343,
                  "uses": 3, "revoked_at": 0, "state": "open"}]}

    DELETE /api/v1/invites/{id}          (the operator token)

    {"id": "9c41d07ab25e33f0", "revoked": true, "state": "revoked"}

Newest first, at most 200. `state` is `open`, `expired` or `revoked`; `uses` counts the machines that enrolled by it, since one code on a projector is how a room joins.
The list never carries the token or the whole code: `id` is a digest of the token and `code_hint` the code's first group, so a copy of the store (D37) lets nobody in.
After a revoke its link is refused at `POST /devices/enrol` (401, as for any invitation that is not valid) and its code at `POST /invites/claim` (404, the one answer); a machine already in by it stays in.
`revoked` is false when it already was; 404 for an id that names nothing; 503 on a coordinator that keeps no store.
Invitations minted before this record existed are not listed and cannot be revoked; they run out within a week.

## Reviving a rejected job

    POST /api/v1/jobs/{job_id}/revive?reason=...      (the operator token)

    {"job_id": "...", "state": "hibernating", "resume_step": 4460}

For a rejection that was the pool's absence and not the job's fault, found after the fact (D24).
The job goes back to sleep at its frozen resume point and wakes on the ordinary morning path once the pool can hold it.
409 when the job is not rejected, or has no frozen checkpoint at its `resume_step`.
What the rejection paid stays paid; the work after the wake is paid when the job ends.

## Cancelling a job

    DELETE /api/v1/jobs/{job_id}?reason=...

    {"job_id": "...", "state": "cancelled", "cancelled": true, "was": "running"}

Idempotent. `cancelled` is false when the job had already finished, which is not an error - a
dashboard cannot know whether an earlier press landed. Terminal states are left alone.

## Deleting an ended job's files

    DELETE /api/v1/jobs/{job_id}/files                (the operator token)

    {"job_id": "...", "state": "failed", "freed_bytes": 5216000000}

What an ended job keeps without it (D119, D43): a finished job its model's shards, a cancelled job nothing, a rejected or failed job everything a revive reads, for 7 days.
This deletes what is left now, a finished job's model included, so its download answers 409 afterwards.
The job's record, curve, timeline and credits stay.
409 when the job has not ended: cancel it first.
A job refused for the coordinator's disk while ended jobs hold files there carries `job-no-disk-ended`, which names the largest of them.

A cancelled job **settles**. D14 meters completed micro-batches, and twenty of twenty-four steps
is twenty steps of real work however the run ended. What separates it from a failure is that
nothing went wrong, so it is never recovered: the dispatcher skips terminal jobs, and
`resume_step` is deliberately left at -1 so a re-submit starts clean rather than inheriting a
half-finished run's checkpoint.

### How the stop reaches a stage that is training

Not by pushing anything at it. A supervisor running a trainer is blocked reading its stdout and
is polling for nothing, so there is nowhere to push to - and on this pool half the machines
cannot be dialled at all.

What it *is* doing is posting progress every couple of seconds, and that response already carries
the job state. The reporter thread watches for `cancelled`, sends the trainer SIGTERM, and gives
it 15 seconds before SIGKILL. Nothing new has to be reachable.

The trainer installs a SIGTERM handler that raises `SystemExit`. Python's default disposition
ends the process where it stands - no unwinding, no `finally`, and no chance for torch to release
the CUDA context, which is the one failure on this pool that needs root to clear. `SystemExit`
and not an `Exception`, so a cancel is not reported as an error: being asked to stop is not a
fault.

Measured end to end: a two-stage Qwen3-4B run cancelled at step 8 released 4454 MiB on one node
and 6971 MiB on the other within 25 seconds, both agents returned to polling, and credits settled
at 0.29952 and 0.16929.


## A machine's storage, where the page reads it (N7)

    POST /api/v1/workers/heartbeat   {"node_id", ..., "storage": {"free_bytes", "total_bytes", "removable", "folders": [{"name", "what", "kind", "bytes"}]}}
    GET  /api/v1/workers             workers[i].storage   the same, or null until that machine has measured

What `dscp storage` prints on the machine, measured by its agent every five minutes: the command, the app (from `status.json`, with the root) and the page (from here, without it) show one report.
Only these fields are kept, and at most 32 folders.

## What is wrong on a machine (Sprint O)

    POST /api/v1/workers/heartbeat   {"node_id", ..., "problems": [{"code", "kind", "sentence", "remedy"}]}
    GET  /api/v1/workers             workers[i].problems

The codes, kinds (`fixing-itself`, `one-action`, `cannot-run`), sentences and remedies are `daemon/problems.json`, the file the worker is built with.
A list replaces the last one, so an empty list is how a fixed problem goes; a heartbeat without the field changes nothing.
Kept only under a code the catalogue has, at most 16, each text at most 400 characters.

### A job that cannot be placed (Sprint O)

    GET  /api/v1/jobs/<id>                problem   {code, kind, sentence, remedy} | null

A job turned away at admission or planning keeps its `reason`, and beside it the same thing as the catalogue says it, which the job's page draws with its remedy.
Five codes: `job-needs-lab`, `job-no-machines`, `job-too-large` (with what it needs and what is free), `job-no-disk`, `job-no-credit`.
A refusal the catalogue has no code for (the planner's own arithmetic) leaves `problem` null and the page shows `reason` as before.
The problem stands only while it is still the job's reason: a job refused for now and placed later stops showing it. It is kept in the database (`jobs.problem`).

### Turned away at the door (Sprint O)

    GET  /api/v1/workers                  refused[i]   {name, address, at, tries, code, kind, sentence, remedy}

A machine refused at `/workers/register` or `/devices/enrol` never registers, so it is on no list: its owner reads a sentence, and the pool's owner saw nothing.
The coordinator keeps each refusal for an hour, one entry per name and address with a count of its tries, at most 32, in memory.
Three codes: `joiner-version` (another release, with the command to run on that machine), `joiner-refused` (an invitation that expired or was never this pool's) and `machine-name` (a name that cannot be a file name, with what to set on that machine).
The list is sent only with the operator token, and is empty for everyone else: the name is whatever an unproven request said, cut to 64 printable characters.
A machine that then registers is taken off it. The Fleet page draws the list above the invitation card.

### Refused for good (Sprint T)

    POST   /api/v1/devices/<id>/refuse   {"reason": "..."}   the owner's
    DELETE /api/v1/devices/<id>/refuse                        lets it back
    GET    /api/v1/devices               devices[i].refused   true | false
    dscp coordinator refuse <machine> [why]   |   dscp coordinator admit <machine>

`DELETE /workers/<name>` evicts: the token is revoked, and the machine's key buys another at its next heartbeat.
Refusing is kept on the device record, so it holds across restarts of either end.

- **Asked wherever a key or a name buys a token**: `/devices/enrol`, `/devices/resume` (after the signature, so only the machine itself learns it) and `/workers/register` (by the device it names, and by its name when it names none).
  Each answers `403` with the header `x-dscp-refused: 1`.
- **The machine says so**: its problem `device-refused`, on its status, in the app and under `dscp status`, with who to ask.
- **Refusing drops it from the pool at once** and closes its session, as eviction does.
- **The reason is the owner's note** and is in the audit log, not in `GET /devices`.
- **It holds against the key and the name, not the person.** A machine that makes a new key and takes a new name is one nobody has seen: it gets in with an invitation that has not run out, or the shared secret.

### A machine's share of the API (Sprint T)

Every route that takes a worker's token counts the request against that machine: 6000 a minute by default (`DSCP_MACHINE_RPM` on the coordinator, 0 for no limit).
Past it the answer is `429` with `retry-after`, until the minute on the coordinator's clock turns.
The ceiling is far above what a machine at work asks; it exists so that one in a loop cannot keep the others from being answered.
Nothing is counted on an open pool, which has no tokens to count against.

### A machine's link to the coordinator (O16)

    GET  /api/v1/workers                  workers[i].uplink_mb_s   MB/s, or null until it has sent a sync, or none in six hours

Timed from the machine's own sync uploads, as the coordinator reads the body: the one link every outer step crosses, and the one no probe measures.
The median of its last five uploads of a megabyte or more, because a smaller one is mostly round trips and a checkpoint sharing the link slows one upload, not the next.
Kept in memory, like the probes: a coordinator that restarts knows it again from the next sync.
And for six hours (`UPLINK_FRESH_S`): a laptop's link is the network it is on now, so an older reading is null, and a machine left out for one is tried again.

    POST /api/v1/jobs/{id}/sync/{n}       -> {..., "uplink": {"mb_s", "sync_s", "covered_s", "slow"}}   pre-training only

What the planner does with it, for a pre-training job (`../research/RELAYED_MACHINE.md` 3.2).
A stage's share of a sync is the job's measured sync bytes per layer times its layers, up and back at its `uplink_mb_s`: `sync_s`.
While it syncs, D35 gives the other groups more updates a step, up to `RATE_CAP` (8); the fastest reaches it first, so they can cover `covered_s = sync_every x (8 x its per-update time - the stage's own group's)`, at rate 1.
A machine with `sync_s` past `covered_s` is left out of new groups (`plan`, `replan_group`, admission), and its group is dropped at a close while a group without such a machine remains; a whole plan keeps it when nothing fits without it.
Unknown is not slow: no timed upload, no sync yet, or groups that have not stepped judge nobody, and a LoRA job is never judged.
The reply carries the reading so the worker raises `uplink-slow` with it, and clears it on a reply without one.

### Dialled back: can anybody reach this machine? (Sprint O)

    POST /api/v1/workers/<me>/reachable   {"ports": [47599, 47600], "first": true}
      -> {"address": "<where the request came from>", "ports": {"47599": true, "47600": false}}
    GET  /api/v1/workers                  workers[i].dialable   true | false | null (it has not asked)

A machine cannot see its own firewall from inside, and a closed port looks to every other machine like a dead peer.
The agent asks at start and every ten minutes, naming only ports it is listening on: the probe listener, and the data plane's first port, which it holds for the moment of the test unless a stage has it.
The coordinator opens a TCP connection to each (2 s) and says what answered.

- **Only the address the request came from, and only ports 47599 to 47620.** Nothing in the body names an address. A route that dialled what its caller chose would be a port scanner lent to whoever holds a worker's token.
- **A closed port is the machine's problem `port-closed`**, in the catalogue's words with the command for the firewall it runs (`ufw`, `firewalld`, or the range in plain words); an open answer clears it.
- **A machine the coordinator cannot dial is planned as the dialling end** of every link: closed to the coordinator is taken as closed to each peer, on every port a boundary could use, until that peer measures the port itself (`POST /workers/port`).
  An open answer constrains nothing: the coordinator getting through says nothing of a peer's path.
- **A machine with two addresses asks from each**, binding the request to one address at a time, and `"first": false` on all but the first keeps what the round has learned so far; a request without the field starts a round, which is what an older agent sends.
  A port counts as open if any address answered on it, since a peer is handed every address and tries them in turn.
  Closed at one address and open at another is the machine's problem `port-closed-on`, which names both.
- **Closed everywhere, and dialled at an address that is not the machine's own, is `behind-nat`** (S19): the answer's `address` is where the coordinator dialled, which behind a NAT is the router, and no firewall command on the machine can help.
  Only addresses with a route to the coordinator can be asked from: a cable the coordinator is not on is measured by the two machines on it.
- **An older coordinator answers 404** and the agent learns nothing and says nothing.

## Sealed: the same API over TLS on the pool's key (Sprint T)

    GET /api/v1/pool                  {"pool_id", "public_key", ..., "sealed_port": 47616}   0 when there is none
    join link                         ...,t=<invitation>,s=47616
    python -m daemon.coordinator --tls-port N       `dscp coordinator` passes its port plus one

The coordinator answers on a second port over TLS.
Its certificate is the pool's Ed25519 key signed by itself, made at each start; nothing has to vouch for it, because a machine that joined holds the pool's id and the id is the hash of that key.

- **The worker checks the key and nothing else** (`worker/src/pin.rs`): a certificate for any other key is refused whatever it says, and the handshake's signature is checked as any TLS client checks it.
- **A link with `s=` is followed there only.** The invitation is never said in the clear to a pool that can hear it sealed.
- **`pool.json` gains `sealed`**, the same addresses as `bases` over TLS. Once it is there the agent uses nothing else: a pool that stops answering sealed is not answered in the clear.
- **A machine that joined before** reads `sealed_port`, proves the pool there, and writes `sealed` itself at its next start.
- **The plain port stays**, for the page (a browser cannot pin, and does not accept an Ed25519 certificate at all) and for machines from before this. The desktop app reads over the sealed port with the worker's own pin (since 2026-10-08).
- **A sealed port that cannot be bound** is said at start (`sealed: no`) and the pool runs plain, with no `s=` in its links.
- The cable's bulk route (D28) uses the scheme of the base it stands in for.

## The pool's state on every machine (D37, Sprint U)

A pool dies with its coordinator while that machine's disk is the only place the pool's state is.
So every machine holds a copy, and this is how it gets one.

    GET /api/v1/replica?node_id=<me>&have=<term>.<seq>     a worker's token
      200  the database, with x-dscp-term, x-dscp-seq, x-dscp-sha256
      202  {"state": "current", "term", "seq"}             what you hold is the one on offer
      403  asked over the plain port of a pool that has a sealed one
      404  this coordinator keeps no database

- **A term and a sequence** number the state. The term is whose turn at coordinating it is (1 until an election, which is not built); the sequence counts copies made. Both are in the database itself (`pool_state`), so a copy says which copy it is.
- **A copy is made when one is asked for and something was written since the last**, and at most every ten seconds: training writes a row a step, and a copy a step would be the coordinator doing nothing else.
- **It is SQLite's backup, checked** (`quick_check`) before it is offered, never the file as it lies: the database is in WAL mode and a plain copy can miss what is still in the log.
- **Join codes are not in it.** A code is good for minutes and buys a place in the pool. The rows are deleted from the copy and the file rewritten so the pages they were on go too.
- **Over the sealed port only**, where the pool has one.
- **An agent asks when it registers and after every heartbeat**, and keeps the answer in `$DSCP_HOME/data/replica/`: `orchestrator.db`, and `replica.json` with the term, the sequence, when and from where. A copy that does not match its digest is not kept, and the one before it stays.

### The files the rows name

The database holds no weights. Its rows name files beside it, under `shards/<job>/`: the global weights and outer momentum at a job's last close, the point it resumes from, uploaded shards.
A copy of the database alone knows every job and can resume none, so a standby holds those too.

    GET /api/v1/replica/files?node_id=<me>
      {"files": [{"path": "shards/<job>/<name>", "bytes", "sha256"}], "left_out": [{"job_id", "bytes"}]}
    GET /api/v1/replica/files/<job>/<name>?node_id=<me>     the file, with x-dscp-sha256; ranges honoured

- **Only jobs that are not over.** A finished job's artefact is fetched by whoever wants it, and a successor has nothing of it to resume.
- **A private job is in `left_out` for a Tier 2 machine** (D12, D55), and its uploaded dataset is not listed: a laptop may stand in, and holds none of it.
- **A job whose files pass `DSCP_REPLICA_MAX_GB` (2) is in `left_out`.** A LoRA job's files are megabytes. A full-weight job's global weights are the model, rewritten at every outer close, and sending that to every machine at every close would cost the pool more than the sync it protects. A standby knows it does not hold such a job; what a successor does about one is not decided (`RESUME.md`, U2).
- **An agent fetches what it lacks whenever its copy of the database changes**, by digest, continued when cut, into `data/replica/shards/`, and drops what is no longer listed. `files.json` beside them says what it holds.
- **A name is never a path.** The coordinator finds a file by listing the job's folder, and an agent writes `shards/<job>/<name>` and refuses anything else.
- **A store opened on a copy finds its files.** Rows name a file by the whole path it was written to, which on a standby is another machine's disk. At open, a row whose file is not there and is under this database's own `shards/<job>/` is pointed at that one (`Store._rebase`). The same serves a home that was moved.

### Who is here, and the order they would coordinate in

    GET /api/v1/replica/roster?node_id=<me>
      {"roster": [{"id", "node_id", "public_key", "tier", "wired", "battery", "dialable",
                   "free_gb", "replica": [term, seq], "boot_at", "host", "addrs"}],
       "order": ["<id>", ...], "unable": ["<id>", ...]}

- **The roster is every machine that is here now and has a key.** Here now, because a ballot comes from a machine that is running; with a key, because a ballot is a signature. A machine that was refused is not in it.
- **Most of a row the pool already knew**: the tier its owner gave it, whether it has a cable, whether the pool could dial it back, how much room it has, which copy it said it holds when it last asked for one.
  Two facts only the machine knows ride on its heartbeat as `standby`: `battery` (whether it has one at all) and `boot_at`.
- **A machine can coordinate at all** only if the pool has dialled it back, it holds a copy, and it has 5 GB free. The rest are in `unable`.
- **The order** is anchors before contributors, a cable before none, no battery before one, the fresher copy (a term before a sequence), the longer up (to the hour), then the id.
  It is one rule in two places, `daemon/models/succession.py` and `worker/src/succession.rs`, and `daemon/succession.json` is the cases both are held to. `order` is the coordinator's working of it; a machine works it out again from `roster` and does not read `order`.
- **The same rows are in every copy of the database** (`roster`), written when the copy is made, for the machine that takes over.
- **An agent keeps it** as `data/replica/roster.json` at every heartbeat, and `dscp status` says where the machine stands: "If the coordinator went, this machine would be first of 3 to stand in", or that it could not and what it needs.

### By whose word a machine may coordinate

A row of the roster is what a machine and the coordinator say about it. One field is not a claim: `may_coordinate`, the pool's signature.

    "may_coordinate": {"pool_key", "device_id", "device_key", "expires", "signature"}
    signed: DSCP-COORD-V1:<pool id>:<device id>:<device key>:<expires>      Ed25519, the pool's key

- **Authority moves by this and never by the pool's key.** The key stays on the machine that made the pool. A machine that takes over shows the statement it was given while the pool could still speak.
- **Given only to a machine that could coordinate** (above), at every roster, good for seven days: a weekend without the coordinator still has an heir, and a machine refused on Monday is no heir by the Monday after.
- **Checked against the pool id a machine has held since it joined**: the pool's key hashes to that id, the device's key hashes to the device id, the signature is over both and the date, and the date has not passed (`pool.verify_statement` in Python, `pool::verify_statement` in the worker, one statement in `worker/coord.selftest.json` for both).
- **`dscp status` says whether a machine holds one**: "The pool has said it may, for 6 more day(s)", or that it holds no word and would not be followed.

Whether a voter can reach a candidate is not in the order. That is what makes it a vote: each machine takes the first in the order that it can dial.

### A machine in the pool's place

    GET /api/v1/replica/roster     ... "word": {"pool_key", "made", "ids": [...], "signature"}
    signed: DSCP-ROSTER-V1:<pool id>:<made>:<sha256 of the ids, sorted, joined by ",">     Ed25519, the pool's key

    ballot: {"term", "candidate", "voter", "voter_key", "signature"}
    signed: DSCP-BALLOT-V1:<pool id>:<term>:<candidate>:<voter>                           Ed25519, the voter's own key

    GET /api/v1/pool               ... "term": 2
    GET /api/v1/pool/claim         {"claim": null}                                         the machine that made the pool
                                   {"claim": {"term", "statement", "roster", "ballots"}}   a machine in its place

A machine that takes a pool over does not have the pool's key and never will.
It shows a **claim**, and every other machine counts it against the pool id it has held since it joined (`election.tally` in Python, `election::tally` in the worker, the cases in `daemon/election.json` for both):

- **the pool's word that it may** (`statement`, above), still good;
- **the roster the pool signed** (`roster`): a majority is a majority of this list, and a machine that takes over cannot be the one that says how many it had to convince. The pool signs it again only when the list changes, so every machine holds the same word. A claim counted against a roster older than the one a machine holds is refused: a pool of one machine last week is not a majority of the pool today;
- **ballots**, one a machine of that roster, each signed with that machine's own key, for this candidate at this term. One bad ballot refuses the whole claim.

More than half of the roster is **elected**. Half is not: two halves of a partition would each have it.
Fewer still verifies, and is what a person makes with one machine left:

    dscp coordinator takeover

- It refuses while the pool is being coordinated by anybody, and on a machine the pool never spoke for, or whose word has run out, or that holds no copy.
- It puts the copy from `data/replica/` where a coordinator keeps its database, writes `coordinator/claim.json` (the claim the other machines elected it with when they did, and otherwise this machine's own ballot at the next term), and starts the coordinator on the pool's port.
- **It coordinates on its own key** (`election.Regent`). Its certificate on the sealed port is for the device key its claim names, and `/pool/prove` signs with it.
- **It repeats the pool's words and gives none.** The roster it serves carries the statements the pool signed, while they are good, and the last list the pool signed. A machine that arrives after is in the pool and has no vote.
- **It invites nobody**: `POST /invites` answers 409 and says only the machine that made the pool can. An invitation is a MAC under the pool's key.
- **Every worker token is void**, as after any coordinator restart, and each machine comes back by its own key (`/devices/resume`), which is in the copy.
- **Its word runs out with its statement.** Started again after that, it refuses to start: seven days after the pool last spoke, nobody coordinates it without the machine that made it.

**Which coordinator a machine follows** (`pool::reachable`, at an agent's start and at every heartbeat the pool leaves unanswered from the third on): the pool's own, proved by the pool's key, unless this machine has followed a later term. Then, or when the pool does not answer, each machine of the roster it keeps is asked for a claim, best first.
An elected claim is followed.
A claim a person made is followed by that person's own machine, and by another only on a person's word there: `dscp follow <machine>` names it by the name the pool shows it by (2026-10-07), kept in `data/replica/follow` until `dscp follow off`.
Without it another machine's agent says who took over and by how many, names that command, and stays where it is.
Following still checks the claim against the pool's word that the machine may coordinate; the name only says whose claim to accept unvoted.
`pool.json` records the term followed, so a machine that followed a stand-in does not go back to the machine that made the pool when that one returns at its old term.

**The vote** (`worker/src/vote.rs`, 2026-10-05). Nobody tells a machine its coordinator is gone; its heartbeats go unanswered.

    GET  /api/v1/pool/candidate    {"term", "votes", "of", "elected", "candidate": {"term", "replica": [term, seq], "statement", "roster"}}
    POST /api/v1/pool/ballot       {"ballot": {...}, "roster": {...}}     200 {"term", "votes", "of", "elected"}
                                                                          409 {"detail": why it is no ballot for this candidate}

Both are answered by the **worker** of a machine that is standing, on the pool's port, in the clear, to anybody; no coordinator is running when they are.
Nothing in them is believed that is not signed: a ballot by its voter, a roster by the pool, the candidate's right to stand by the pool.

- **After three heartbeats unanswered (90 s) a machine stands**, when the pool said it may coordinate, it holds a copy, and it is among the machines that could (`succession`). The machine that made the pool never stands against itself. Its term is one past its copy's, past the last it followed, and past any term it gave another machine its ballot in.
- **One heartbeat later (120 s) every machine votes.** It asks the machines of its roster in the order of the rule, takes the first it can dial that is standing with a copy not older than its own, and gives it one ballot, with the roster word it holds. A candidate shown a newer roster the pool signed counts against that one.
- **One ballot a term, on disk before it is sent** (`data/replica/ballot.json`, written and synced). A machine that restarts sends the same ballot again; it never gives a second at that term or an earlier one. A person's `takeover` keeps the same record.
- **A candidate with the ballots of more than half the roster coordinates, by itself** (2026-10-07). It writes the claim (`data/replica/elected.json`), does what `coordinator takeover` does with it, gives up the port and starts the coordinator on it, as a child of the agent. The agent starts it again at a later heartbeat if it stops, and at its own start after a reboot, waiting up to three minutes for it to answer before it looks for its pool. An agent stopped by hand leaves the coordinator running; under a unit they stop together.
- **A candidate nobody chose in a minute makes way.** A minute is two heartbeats past the one it was first voted at; each place down the order waits one heartbeat more, so the best machine goes first and not all at once. If another machine it can dial is standing, it stands aside and votes like any other machine. If none is, it stands again at the next term, where every machine has a ballot to give again and the ones given at the old term count for nothing. A machine that stood aside stands again when nobody it can dial is standing any more.
- **When the pool answers again** the candidate stands down and the claim it held is removed. The ballot stays given.

- **Every machine goes where the pool went, without a restart** (2026-10-07). From the same third heartbeat a silent machine first looks for whoever coordinates the pool now, exactly as an agent does at its start (`pool::reachable`): the pool at another of its addresses, or a machine with a claim it counts as elected. When there is one, every client in the process goes there from its next request, on the key the claim names; its token is void there, so it comes back by its own key as after any coordinator restart. The elected machine's own agent follows the coordinator it started the same way.
- **An agent started while the pool is silent waits**, says so once, and takes part in the vote like one that was running. It no longer stops.

- **The machine that made the pool does not coordinate a pool that has moved on** (2026-10-07). Before it serves, and every minute while it does, its coordinator asks every machine in the last copy of its roster for a claim (`election.moved_on`). One that more than half the roster signed, at a term after its own, shown by the machine it names, ends it: it says who coordinates, since which term and by how many, and exits with status 3, which the unit does not start again (`RestartPreventExitStatus=3`). The check while serving is for a coordinator cut off with a minority while the rest chose another. A person's takeover, with less than a majority, does not stop it.

**Taking the pool back** (2026-10-07), on the word of a person at the machine that made it:

    dscp coordinator reclaim [coordinator args]
    POST /api/v1/pool/handover     {"at", "ephemeral": X25519 public key, "signature"}
    signed: DSCP-HANDOVER-V1:<pool id>:<at>:<ephemeral>                           Ed25519, the pool's key
    200  {"term", "ephemeral", "signature", "nonce", "state": the database, AES-256-GCM}
    signed: DSCP-HANDOVER-V1:<pool id>:<term>:<stand-in's ephemeral>:<maker's>    Ed25519, the stand-in's device key

- Answered only by a machine in the pool's place (409 from the maker), only to a request the pool's key signed within two minutes (403 otherwise), and rate limited as `/pool/prove` is.
- The key is HKDF-SHA256 over the X25519 secret, so nobody on the network reads the state, and the maker checks the stand-in signed its half, so nobody puts another database in its place.
- From the moment it is asked, the stand-in takes nothing in: every route answers 503 but heartbeats, `/health` and the handover's own, so no write is lost after its copy and no machine counts the handover as silence.
- The state carries a table of its own, `handover`: every job's files the stand-in holds, each with its size and SHA-256, the jobs that are not over, and a token. It is inside the sealed state, so nobody can change the list or use the token. The stand-in hard-links the files as they were at its copy into `data/handover/`.

      GET  /api/v1/pool/handover/files/{job_id}/{name}   Authorization: Bearer <token>   the file, in sealed pieces
      POST /api/v1/pool/handover/done                    Authorization: Bearer <token>   the maker has every file
                                                         x-dscp-done: HMAC-SHA256(handover key, "DSCP-HANDOVER-DONE-V1:" + token), 403 without

- A file goes as pieces of 4 MiB, each a 4-byte length and AES-256-GCM under a key of the file's own (HKDF over the handover's key and `<job>/<name>`) with the piece's number as nonce. The maker checks the whole file against the size and digest the state gave; a file it already holds as listed is not fetched.
- The maker puts the files beside its `shards/` (`shards.reclaim/`) until every one is whole, then says done, and only then places them: a job that is not over keeps the stand-in's files only, and the maker's own from before go to `shards.before-reclaim/`, because the rows name a file by name and a stale one of the same name would resume the job from the past. A finished job's files are added to the maker's.
- On done the stand-in stops (exit status 3) and renames its `claim.json`, its database and its `elected.json` to `*.handed` and removes `data/handover/`, so its agent neither restarts it nor takes the pool over with them. A maker that asked and did not say done in ten minutes has not taken the pool: the stand-in coordinates it again, and the maker's own state was never touched. Asked again, it hands over again with a new token.
- The maker checks the database, keeps its own as `orchestrator.db.before-reclaim`, raises the term to the stand-in's plus one, and serves on the pool's key. Every machine follows it there as it follows any later term.
- Not automatic, on purpose: a machine that comes and goes would move the pool each time, and each move voids every token.
- Carried via replica: a job's uploaded dataset and built corpus (`GET /api/v1/replica/datasets/{dataset_id}`).

**The coordinator's environment, ahead** (U5b step 6, 2026-10-07). A machine the pool said may coordinate builds the coordinator's Python environment on a thread while the pool answers, so while the network is there, unless the training runtime already serves; it retries hourly if that fails. Taking over then needs no network.

**A job in flight crosses a takeover** (2026-10-07, `netns_pilot.py --takeover`, every check passed): three machines in namespaces, the coordinator's machine cut off in the middle of an interval, a stand-in elected in 140 s, the job training again under it 284 s after the cut with no restart, and the old coordinator's machine following it and its coordinator standing aside on its return. What a stand-in does with a job it took from a copy:
- A machine a job names that never comes back to it is let go 120 s after its dispatcher first looks (`ABSENT_AFTER_START_S`), as one it had watched go quiet then: it never watched the old coordinator's own machine answer, and before this its group was owed every outer step for good.
- Its copy is up to a heartbeat behind the machines, which may have been served outer steps since. The first upload past the step the copy held, before anything else has arrived, says where the job is, and the stand-in catches up to it (`outer step caught up` in the audit trail); its global weights stay the older ones until the next close, which at the default outer momentum of 0 reads none.

**A stand-in asks too** (2026-10-07): before it serves and every minute while it does, as the maker does, by its claim's term. Found coordinated at a later term by a claim more than half the roster signed, it stops (exit 3) and sets its claim, its database and its `elected.json` aside as after a handover, so its agent follows the other instead of starting it again.

A person on a second machine can follow a stand-in using `dscp follow <machine>` (2026-10-07).
**The operator's token is not good at a stand-in**, by decision (D37, confirmed 2026-10-08). A stand-in makes its own secrets on first start and nothing carries the pool's across, so while it coordinates, submitting and cancelling take the token in its `coordinator/secrets.json`, which only a person at that machine reads (`dscp coordinator secrets` there).

**A large job's weights at a stand-in** (D39, 2026-10-07). A job over `DSCP_REPLICA_MAX_GB` is copied to no standby, so a stand-in has its row and not its global weights. Its next close is the plain mean of what the groups send, as a job's first close is (`outer step closed without the global weights` in the audit trail). Every group trained on from the same weights it was last served, so at the default outer momentum of 0 that is what an update against those weights would give, and nothing is collected from the groups. What is lost is a momentum other than 0, and a late group's merge for that step.

**A corpus at a stand-in** (U2, 2026-10-07). A stage that holds a job's corpus whole offers it again each time its supervisor follows the pool somewhere else, so a stand-in started from a copy gets it from the machines. A stage holding only the windows it is leased asks for them until shortly before its trainer stops waiting (840 s of the trainer's 900), while the pool may be choosing another coordinator and while the new one has no corpus yet.

**An uploaded dataset at a stand-in** (U2, 2026-10-07). `/replica/files` lists the uploaded dataset (`file:<id>`) of every job that is not over as `datasets/<id>`, served at `GET /api/v1/replica/datasets/{dataset_id}` (a device's token, sealed port only, like the job files). A standby keeps it in `data/replica/datasets/`, and a takeover puts it where a coordinator keeps them, so a stand-in can build the corpus again if no stage holds it.

## One version per pool (Sprint P)

    POST /api/v1/workers/register   {"node_id", ..., "version": "0.11.0"}
    200  {"registered": true, ..., "pool_version": "0.11.0"}
    409  {"detail": "this pool runs 0.11.0 and this machine runs 0.10.1: ... dscp upgrade v0.11.0"}   x-dscp-pool-version: 0.11.0
    GET  /api/v1/workers            workers[i].version

The pool's version is `DSCP_POOL_VERSION`, which `dscp coordinator` sets to its own.
Unset (a coordinator from a checkout), `pool_version` is empty and nothing is refused.

### A machine turned away aligns itself (since 2026-10-08)

    GET  /api/v1/release/SHA256SUMS        the signed list of the release the coordinator is
    GET  /api/v1/release/SHA256SUMS.sig
    GET  /api/v1/release/<asset>           an asset the list names; 404 for anything else

- **The coordinator holds the release it is.** At start `dscp coordinator` looks for a signed list that names its own binary: the one `dscp upgrade` (or an earlier alignment) kept in `$DSCP_HOME/release/`, else the one published for its version. Found, it copies itself beside it and serves the folder (`DSCP_RELEASE_DIR`); not found (a build of one's own, a private repository), it says `release  : not held` and machines are told to run `dscp upgrade`.
- **Open to anyone**, as the published release is: the bytes are checked against the key the asking binary carries, never trusted for where they came from.
- **An agent turned away with a 409** fetches the list, its signature and its asset from the coordinator over the connection it already uses (pinned where the pool is sealed), puts the asset in place of its own binary as `upgrade` does, and starts again as it with the same arguments (the same process, `exec`). Only before any work: at its start, or when idle after the pool came back on another version.
- **Once per version.** A release that, started, is still not the pool's version is not fetched again (`DSCP_ALIGNED_TO`); the machine says so and stays turned away.
- **A build of one's own does not align** (it would be overwritten by the release); `DSCP_ALIGN=1` makes it, `DSCP_ALIGN=0` stops a release from doing so.
- **`status.json` `aligned_from`** names the version an agent ran before it aligned at this start; the desktop app says so on *This machine* and in a notification.
- `tests/integration/test_align.sh` checks all of it from the binary, with the release signing key.

### The Python a runtime is built on (N8, since 2026-10-08)

    GET  /api/v1/runtime/<build>           cpython-<version>+<date>-<platform>-install_only.tar.gz; 404 otherwise

The coordinator serves the standalone CPython its own runtime was built on, from its `pip-cache/` (`DSCP_RUNTIME_DIR`).
An agent with no runtime asks its pool for it before GitHub, and so does a machine building the coordinator's environment ahead of a takeover; either copy is checked against the digest the binary carries, so the route is open to anyone.

## Health, metrics and the audit trail

The inference-era `/health` above answers 200 whatever is happening behind it.
For the training deployment there are two endpoints on the router itself, plus a log channel.

### `GET /api/v1/health`

    {"status": "ok", "surface": "orchestrator",
     "checks": {"dispatcher": {"ok": true, "running": true, "ticks": 42,
                               "seconds_since_tick": 3.1, "interval_s": 10.0, "detail": ""},
                "store": {"ok": true, "path": "data/orchestrator.db", "detail": ""}},
     "jobs": {"queued": 0, "running": 1, ...},
     "workers": {"registered": 3, "dispatchable": 3}}

**503 when `status` is not `ok`**, rather than a 200 carrying `degraded`, so that `curl -f`, a
systemd `ExecStartPost`, a compose healthcheck and a load balancer all agree with the body
without any of them having to parse it.

Two things can be broken while the process still answers, and these are them.

The **store** is pinged rather than assumed: holding a handle open is not evidence the file is
still there, and an unmounted volume, a deleted database and a full disk all leave the handle
looking fine.
No store at all is reported healthy, because working entirely in memory is a legitimate way to
run this and the suite does it.

The **dispatcher** is wedged when it is running but has not completed a pass in three intervals.
One missed pass is a slow store or a long solve; three is a thread that is not coming back, and
that is the failure worth alerting on: nothing gets planned, nothing gets recovered, and every
job sits at `planned` looking like it is about to start.
A dispatcher that was never started is **not** a fault - the suite and `POST /dispatcher/tick`
both drive the loop by hand.

`scripts/ops/orchestrator.py` serves the same check at plain `/health`, which is the path
`scripts/ops/pool.sh` already curls.
It used to be a hardcoded dict, so the pool script reported an orchestrator up when its loop had
stopped.

### `GET /api/v1/metrics` and `/api/v1/metrics/prometheus`

Jobs by state, `queue_depth` (queued + admitted + planned - what is waiting on the pool rather
than running on it), total D13 restarts, workers by tier and by health, dispatcher ticks and
`wedged`, and settled credit per node with the verified share separate.

Everything is derived on read from state the orchestrator already holds, so there is no counter
to keep in step with reality and nothing to reset.
The cost is that counts are current rather than cumulative: `done` is how many finished jobs this
orchestrator remembers, which after a restart is how many are in the store.

### The `dscp.audit` channel

A job's row in the store is overwritten on every transition, so the store remembers only where a
job ended up.
`dscp.audit` is the record of how it got there:

    {"ts": "...", "level": "INFO", "logger": "dscp.audit", "event": "job state changed",
     "job_id": "6620596bc76a", "was": "running", "now": "failed",
     "reason": "CUDA out of memory: tried to allocate 1.2 GiB", "steps_done": 6, ...}
    {"event": "credit settled", "entry_id": "07ff85406f744556", "node_id": "lab0",
     "credits": 0.045640260255744, "flops": 4.5640260255744e13, "microbatches": 7,
     "verified": true, "final_state": "failed", ...}

Every state change funnels through `JobQueue._persist`, including the ones the dispatcher makes
by hand during recovery, so one hook catches all of them.

Configure with `--log-level`, `--log-format text|json` and `--log-file` on
`scripts/ops/orchestrator.py`, or `DSCP_LOG_LEVEL` / `DSCP_LOG_FORMAT` / `DSCP_LOG_FILE` for
`daemon/main.py`.
The file is **always JSON lines** whatever the console format is: a human reads the console, and
an audit trail that has to be parsed back out of aligned columns is not one.
It rotates at 16 MB, five backups.

On the worker, levels are syslog priority prefixes that journald reads natively, emitted only
when systemd is listening (`JOURNAL_STREAM` is set), so `dscp-worker doctor` in a terminal prints
what it always printed.
`journalctl -p err -u dscp-worker` now returns the failed job and the trainer that ignored
SIGTERM, which it previously did not because every line arrived at the same priority.


## Dataset privacy (D12, revised 2026-08-30)

    POST /api/v1/jobs  {"dataset_privacy": "public" | "private", "tier1_only": bool, ...}

`dataset_privacy` defaults to `public`, which is what the pool is declared for.
`private` **implies `tier1_only`** and the job is planned on lab machines alone; if there are none
that can hold it, the submission is refused with 409 rather than downgraded.
A job that asked for privacy and got planned onto student laptops is the failure this exists to
prevent, so it is an error and not a warning.

`tier1_only` is separately settable on a public job: a reason to keep a run on the lab machines
need not be about the data. Both fields come back on `GET /api/v1/jobs/{id}`, because a submitter
who asked for private data and sees `tier1_only: false` is looking at a bug.

### Why first-*k* was not enough

For a causal LM the labels are the input ids shifted by one, so **the labels are the raw text**.
Only the last stage computes the loss, and D12 pins the submitter to the **first** *k* layers.
The mechanism defended the activation stream and said nothing about the thing that carries the
data in plaintext.

The trainer used to read the corpus at **both ends** - the first stage embedded it, the last
recomputed the same batches to score them - and a comment called that a privacy property:
*"labels never cross the wire."*
True, and not the protection it sounded like: the last stage was not being kept from the data, it
was being handed a second copy. Nothing leaked only because the corpus was a public hardcoded
string.

Labels now travel forward **with the activation**, in the same frame:
`batch x seq` int64 is about 5 KB against a megabyte, so it is free.
Two things follow.
The exposure is explicit - the code states that the last stage receives the submitter's text,
instead of a comment denying it.
And **only the first stage reads data**, which is the stage the submitter's own machine holds, so
dataset delivery is one machine's problem rather than two.

Ringing the pipeline - head and loss on stage 0 - was the only option that preserved first-*k* as
written, and was rejected on cost: a boundary hop on every step for the life of the project, to
defend a mechanism D12's own text calls defence in depth that must not be overstated.


## Datasets (#19)

Two sources, because they fail in opposite directions.

    POST /api/v1/datasets          <the corpus as the raw body>
      -> {"dataset_id": "<blake2b>.jsonl", "bytes": N, "source": "file:<id>"}
    GET  /api/v1/datasets          list what is stored
    GET  /api/v1/datasets/{id}     the corpus, for a worker holding a job that names it;
                                   with x-dscp-sha256, and 206 for the rest when asked by Range

Then on submission:

    POST /api/v1/jobs  {"dataset": {"source": "file:<id>" | "hf:<name>",
                                    "format": "text" | "instruction",
                                    "holdout": 0.05, "seed": 1234, ...}, ...}

Omit `dataset` and the job runs the **three-sentence smoke corpus**, which proves the pipeline
computes what one process would and teaches the model nothing.
That distinction matters: a loss curve from the smoke corpus is a correctness signal, not a
learning signal, and every run before 2026-08-31 was one.

### Built corpora, shared (D37)

A dataset is text; what a trainer reads is the tokenised corpus built from it, named by a key over the dataset, the tokenizer and the width (`daemon/data/prepare.py::cache_key`).
The key is the same on every machine, so one machine builds a job's corpus and the rest fetch it.

    GET /api/v1/corpora/<key>.bin?node_id=<me>
      -> 200  the file, with x-dscp-sha256: <digest of the whole file>
      -> 206  the rest of it, when asked with Range: bytes=<have>-
      -> 202  {"state": "build", "builder": "<me>"}     nobody has it, and you are the one to build it
      -> 202  {"state": "wait",  "builder": "<other>"}  another machine is building it; ask again
    GET /api/v1/corpora/<key>.bin?node_id=<me>&probe=true
      -> 200  {"state": "ready"}   or   202  {"state": "absent"}   and no claim either way
    PUT /api/v1/corpora/<key>.bin?node_id=<me>&job_id=<job>   <the file as the raw body>
      -> {"stored": true | false, "bytes": N}
      -> 403  from a Tier 2 machine
    DELETE /api/v1/corpora/<key>.bin?node_id=<me>
      -> {"released": true | false}   the builder gives up its claim; the next machine to ask builds

A worker sends the `DELETE` when its trainer stops while it is the builder, or when it cannot hand the corpus over; otherwise a claim lasts 30 minutes.
Corpora are a cache with a cap (`DSCP_MAX_DATASETS_GB`, 20 unless set, on the coordinator and on each worker).
Over it, the least recently used go, never the one just stored or about to be read.
A machine that asks for one that went is told to build, exactly as if nobody had built it yet.

- **The coordinator builds it at submission when it can** (2026-10-04).
  It can when the dataset is an upload (`file:`), the model's tokeniser is in the coordinator machine's `$DSCP_HOME/models/<model_name>/` (or under `DSCP_MODEL_DIR`), and a Python there has `transformers`: its own, or the training runtime beside it.
  It runs `python -m daemon.data.build` as a process of its own, holds the claim as `the coordinator` for as long as that process lives, and answers `wait` to every machine that asks, including in the seconds before the builder has named the corpus.
  When the build fails the claim goes at once and the next machine to ask is told to build.
  An `hf:` dataset, or a coordinator with no tokeniser, is built by a worker as before.
- **Stored from a Tier 1 machine only** (D57). Nothing can check a corpus's bytes against its key, a hash of the inputs and not of the file, and every group of every job on the dataset trains on what is stored.
  A Tier 2 machine that asks is told to build, holds no claim, and keeps what it builds.
- **A private job's corpus goes to Tier 1 machines only** (D12, D55), as its dataset and its checkpoint do.
  The job is told its corpus's name by the stage that reports it, by the `job_id` the sender gives, and by the coordinator's own build, each before the file can be asked for, and keeps it (`corpus_name`).
- **The first machine to ask builds.** Its claim lasts `CORPUS_CLAIM_S` (30 minutes) and is held in memory: a restarted coordinator hands the claim to whoever asks next, and the same machine asking again keeps its own.
- **The first one stored stays.** A second upload of the same key is answered `stored: false` and discarded.
- **Both directions are streamed** and capped at `MAX_DATASET_BYTES` (2 GiB); the coordinator held 80 MB while a 300 MB corpus passed through it.
- **A cut transfer resumes.** The worker keeps the part it received and asks for the rest by range; the digest is checked over the whole file before it is put where a trainer looks.
- **A worker's token, and its own name.** Not the operator token: a corpus is something machines exchange, not something a person submits.
- **A name is 32 hex digits and `.bin`**, or the answer is 404.
- **Nothing here can stop a job.** A worker that gets an error, or no answer, builds its own corpus, as every worker did before.

The trainer asks through its supervisor (`corpus_want`, then the file or a `<key>.build` marker beside it), so an old trainer and an old coordinator each still work with a new other half.

### Leased windows, not the corpus (D25, N6)

A lease is an outer-sync interval long: hundreds of windows, out of a corpus that D21's first workload makes 40 GB.
Where the coordinator holds the corpus, a machine is sent the windows it is leased and nothing else.

    GET /api/v1/corpora/<key>.bin/span?node_id=<me>&width=<ids per window>&seed=<the dataset's>
        &start=<position>&end=<position>&epoch=<n>[&wrap=<k>]      positions [start, end) of an epoch,
                                                                   then the first k of the next pass
        &job_id=<job>[&wrap=<k>]                                   the lease my group holds in this job,
                                                                   issued now if it has none
        &held=<n>&holdout=<fraction>                               n held-out windows, spread over the corpus
      -> 200  a span, with x-dscp-sha256: <digest of it>
      -> 202  {"state": "absent"}   the corpus is not here: ask for the corpus, which says who builds
      -> 202  {"state": "whole"}    fetch the corpus: there is no lease to cut, or the lease is more
                                    than half of it, or over 65,536 windows or 64 MiB
      -> 422  positions the corpus does not have

A span is its own file format (`daemon/data/store.py`, `DSCPSPN`): a header naming the window width, the corpus's window count, the first position, the epoch and the wrap, then each window whole, then the score mask if the corpus has one.
It carries the corpus's window count, so a machine that holds only spans still computes the same permutation and the same held-out set as one that holds the corpus.

- **One fetch an interval.** A stage steps over held-out windows, so it reads a few positions past its lease and wraps to the same positions an epoch later; those are the `wrap`, in the same file. A position no span holds is fetched when it is read.
- **A stage started before the corpus was built** has no lease in its assignment. Asking with `job_id` records the corpus's size from the file, issues the lease and sends its span, so the first interval is leased like every other.
- **The uploaded dataset is fetched only by a machine that builds.** A machine sent the corpus, or spans of it, never reads the text.
- **The trainer asks through its supervisor**: `corpus_want` now names where a span may be put, and `span_want` asks for each later one (a renewed lease, the held-out set); a `.none` beside the path means the pool had none and the stage stops.
- **Nothing changes where the coordinator has no corpus**, or a job leases its whole run at once (`sync_every: 0`): the corpus is fetched or built as before.
- **A worker's token and its own name**, as for the corpus.

**The id is the content hash.** The same corpus uploaded twice is stored once, and a job's
`file:<id>` cannot come to mean different bytes later.
Uploads stream to disk with a running hash and a 2 GB cap applied *while reading*, and land under
their final name only once complete - so a job can never read a half-uploaded corpus, whose
failure would be a truncated last document and a loss curve that looks fine.

A worker skips the download when the file is already there, which is what makes a re-plan onto the
same machine cheap.

### What happens to a document

Packing concatenates documents into `seq + 1`-wide windows with the tokeniser's **EOS between
each**, because a model trained on a stream with no boundaries learns that documents run into each
other. A trailing partial window is dropped rather than padded: padding would need an attention
mask carried through every stage boundary, and dropping at most `seq` tokens from a corpus is
cheaper than that.

**`instruction` format scores only the completion.** The prompt's positions carry `IGNORE_INDEX`,
which is what `cross_entropy` skips. Training a model to predict its own prompt teaches it to
write prompts, and that is the failure that makes an instruction adapter useless while its loss
curve looks fine. Prompt and completion are tokenised **separately and concatenated** rather than
tokenised together and split by character offset - a tokeniser can merge the last character of a
prompt with the first of a completion into one token, and a boundary computed from offsets then
lands inside it.

**The held-out split is by hash, not by position.** Taking the last N% would move every example's
assignment when a document is added, and a held-out set that changes between runs cannot say
whether the second run was better. All groups hold out the same windows; only the training half is
sharded.

**Sharding is by position.** Group `g` of `G` takes every `G`-th window - no coordination, no
message, and no way for two groups to be handed the same window. This isolates data across groups, while outer syncs combine model updates at sync intervals (D34).

Only the **first stage** reads any of this. Since D12's amendment the labels travel forward with
the activation, so dataset delivery is one machine's problem - the one the submitter's own node
holds.


## Held-out evaluation (#24)

    POST /api/v1/jobs  {"eval_every": 5, "eval_batches": 4, "dataset": {...}, ...}

`eval_every` is 0 by default, which is off. With a dataset attached and a non-zero value, the
pipeline runs a **forward-only pass over the held-out split** every N steps and at the last step,
and the last stage reports it.
The windows scored are up to 256 of the held-out split, spread over the corpus by a fixed permutation
of the ids (`held_ids`), so a corpus in document order is not scored on its first documents only.


    {"event": "eval", "step": 19, "loss": 0.974, "batches": 4, "windows": 120}

`GET /api/v1/jobs/{id}` returns it as `progress.eval_losses`, a separate series from
`progress.losses`, and the dashboard draws both against one x-axis - dashed, because held-out
points are measured every N steps and a solid line between them would imply a resolution they do
not have.

Separate because the only reason to have both is to compare them:

    step | train  | held-out
       4 | 0.8200 | 1.0340
      19 | 0.1450 | 0.9740

Training fell 0.675 and held-out fell 0.060. That is memorisation, it is the difference between a
fine-tune worth shipping and one that is not, and it is invisible in either curve alone.

### Why the pass is a fixed size

**Every stage runs exactly `eval_batches` forwards, whatever the held-out set contains.**
The stages agree on the shape of this pass the way they agree on the 1F1B schedule - by both
computing it from the same arguments - and there is no message that could tell them otherwise.
A stage that sent fewer because it happened to hold fewer windows would leave the stage after it
blocked in `recv` for a frame nobody will send, and the dispatcher would eventually fail a job
that was working. So a short held-out set is cycled rather than truncating the pass.

For the same reason `eval_every` is a property of the **job** and not of a machine's environment,
the schedule keys off the **relative** step rather than the absolute one (a replacement machine
starts its loop at 0 whatever `--start-step` says), and the "no dataset means no evaluation"
decision is made from `dataset` alone - which every stage is given - rather than from whether a
particular stage found any held-out windows.

Evaluation runs under `no_grad` with the model in `eval()`, so LoRA dropout is off: dropout during
evaluation makes the number noisy in a way that has nothing to do with the model.


## More than one data-parallel group (#12)

`GET /jobs/{id}` reports which group became the artefact:

    "adapter": {"complete": true, "assembled_from": 0, "redundant_groups": [1],
                "groups": {"0": ["lab0", "lab1"], "1": ["lab2", "lab3"]}}

and the warning on the job says it in prose, as does the dashboard, as does
`dscp.audit`:

    {"event": "adapter assembled from one group", "group": 0,
     "redundant_groups": [1], "stages_redundant": ["lab2", "lab3"]}

### Why one group and not all of them

`n_groups = len(peers) // stages_per_group` will happily produce four groups of one stage from
four lab machines and a model that fits on one card.
When `sync_every: 0`, groups do not perform DiLoCo outer syncs, so redundant groups train without synchronisation.
Merging all four raised `layer 0 is in shards from both lab0 and lab1`, so
`GET /jobs/{id}/adapter` answered 409 forever and `freeze_checkpoint` returned -1, which meant the
job could never be **recovered** either. Both are fixed.

Group 0 by preference, so a job assembled twice produces the same bytes.
Preference and not a rule: a group that has not finished uploading has no artefact in it, and
refusing on that basis while a complete group sits beside it would throw away the run to honour a
tie-break.

Clamping to a single group was the alternative and was rejected: it breaks D16's promise that
volunteers get used once a job is anchored, leaving three of four lab machines idle.
This wastes their compute instead - **the same waste, made visible rather than prevented** - and
it disappears when DiLoCo gives the second group something to do.

## Pre-training from scratch (D21)

    POST /api/v1/jobs  {"mode": "lora" | "pretrain",
                        "init": "pretrained" | "random",
                        "optimizer": "adamw" | "adamw8bit",
                        "dtype": "bfloat16", ...}

The defaults are `lora`, `pretrained` and `adamw`, which is what every job did before these
existed - a worker one release behind an orchestrator that sets them runs unchanged.

`mode: pretrain` trains the stage's own blocks instead of adapters over a frozen base. `init:
random` builds the architecture from `config.json` with no trained weights, which is what makes it
a *from-scratch* run rather than continued pre-training; the two are different experiments and the
difference is invisible from a loss curve, so it is a flag rather than an inference.

Two requests are refused at submission rather than by the trainer, because the answer is the same
and the trainer discovers it after every stage has already loaded a model:

- `init: random` without `mode: pretrain`. Adapting randomly initialised weights trains an adapter
  to correct noise: it runs, it produces a loss curve, and the artefact is meaningless.
- `mode: pretrain` with a quantised `dtype`. A quantised weight has no gradient to take. nf4 exists
  so a *frozen* base fits (D2); full-weight training needs bfloat16 or float32. `nf4` is the
  default dtype, so the plausible mistake is asking for pretrain and forgetting to change it.

A training micro-batch over the wire's 256 MB is refused by the planner, as `job-frame-too-large`,
and only when the plan splits the model: `batch` x `seq_len` x (hidden size x 2, or 4 at float32,
plus 8 for the labels) crosses each boundary as one frame, and one machine holding the whole model
sends none (D80). A served prompt goes in chunks of 2,048 tokens (I8b) and is never refused for it.

`optimizer: adamw8bit` holds Adam's moments blockwise-quantised at 2 bytes per parameter instead of
8. It is **refused rather than silently downgraded** when bitsandbytes is missing: a run that asked
for 8-bit and got 32-bit does not fail, it OOMs several minutes in, on a different machine, with no
indication that the flag was ignored.

### What the planner charges for it

A full-weight stage pays for a gradient the size of the parameter plus Adam's two moments, and
**not** for the weight, which the per-layer cost already covers. Counting it twice over-sizes a
bf16 stage by a third.

| | additional bytes per trainable parameter |
|---|---|
| `adamw8bit`, bfloat16 | 4 (2 gradient + 2 moments) |
| `adamw`, bfloat16 | 6 (2 gradient + 4 moments) |
| `adamw`, float32 | 12 |

Measured on SmolLM2-135M across three RTX cards: 2140 MB planned against 2246 MB used, **5%
under**. Without the term it was 29% under, which is the direction that admits a job and then OOMs
on somebody else's machine.

One consequence is the decision working rather than a regression: **an 8B full-weight job is now
refused** where it used to be admitted. 8B of weights, gradients and moments is ~48 GB against
~21 GB usable on four 8 GB cards. D21 puts pre-training at 1-2B and LoRA at 7-40B, and the planner
enforces that by arithmetic instead of by intention.

### What a full-weight run measured

Job `80517fa859eb`: SmolLM2-135M from scratch, 3 groups x 1 stage, batch 2 x seq 512, 2
micro-batches, 200 steps, sync every 20.

    node-c  g0  2246 MB   94.6 ms/step  train 11.2650 -> 6.2991  held-out 7.0702 -> 6.3510
    node-a  g1  2196 MB  205.5 ms/step  train 11.4426 -> 6.1583  held-out 7.1038 -> 6.3422
    node-b  g2  2196 MB  252.6 ms/step  train 11.3485 -> 6.0154  held-out 7.0733 -> 6.3442

The three held-out losses land within 0.009 of each other across disjoint corpus spans, which is
the outer sync measured rather than asserted. The artefact is 269 MB of bf16, 272 tensors, every
layer present.

**4.3M tokens is 600x short of Chinchilla for a 135M model**, so that run demonstrates the
machinery and not a good model. Say so rather than presenting the loss curve as a result.

## Trading time for memory (#25)

    POST /api/v1/jobs  {"recompute": "none" | "mlp" | "block", "loss_chunk": 128, ...}

Measured on an RTX 3060, SmolLM2-1.7B at nf4, 16 layers, batch 2 x seq 512, all-linear LoRA:

| | peak | step | memory | time |
|---|---|---|---|---|
| none | 3447 MB | 367 ms | - | - |
| `loss_chunk: 128` | 2991 MB | 374 ms | **-13.2%** | **+1.9%** |
| `recompute: mlp` | 2373 MB | 462 ms | -31.2% | +25.9% |
| `recompute: block` | 1770 MB | 514 ms | -48.7% | +40.1% |
| `block` + `chunk 128` | 1321 MB | 564 ms | **-61.7%** | +43.1% |

Losses agree to within 0.005 across every row, which is the point: the arithmetic is unchanged.

### `loss_chunk` is the one to reach for first

The head runs over slices of the sequence and each slice is checkpointed, so its logits are freed
as soon as its loss is a scalar and recomputed in backward.
Peak holds one chunk instead of the whole tensor.

Logits are the largest single tensor in a run - Spike 9 measured 12 bytes per vocab entry per
token, which on Qwen3-4B is 1.8 MB per token against 0.15 for a whole decoder layer.
This is the fixed cost that makes the last stage non-interchangeable with the first, so shrinking
it widens the solver's choice of ends.

Not Cut Cross-Entropy, which fuses the matmul and the log-sum-exp into one kernel and reports far
more. This is plain PyTorch, needs no dependency a student's laptop has to install, and attacks
the same term. The loss is a mean over chunks weighted by how many positions each actually scored,
which is not the same as a mean of means when the last chunk is short or a chunk is entirely
masked.

### Selective recomputation is a middle option, not a cheaper one

The issue that asked for this expected most of the memory for a fraction of the time, citing
Megatron's 70% activation reduction for 2.7% FLOP overhead.
**That does not reproduce here**, and the reason is specific: Megatron's selective recomputation
targets attention's softmax and dropout tensors, which SDPA never materialises in the first place.
That win is already taken (`ATTENTION_IMPL` is pinned for exactly this reason).
What is left to recompute is the MLP, and it costs proportionally - `mlp` and `block` both land at
**0.088 ms per MB saved**.

So `mlp` is worth having for a stage that needs some of the memory back and cannot afford all of
the time, and it is not free.
The issue also said the MLP was 82% of the stored activation; that was computed from the
coefficients before Spike 9 refitted them, and it is 63-74%.

The planner models all of it: `ModelProfile.per_token(mode)` and the `loss_chunk` scaling in
`_fixed_bytes`, so a job that asks for either is planned against what it will actually use.

## Fewer bytes between stages (D32)

    POST /api/v1/jobs  {"boundary_codec": "none" | "int8", ...}

`int8` sends every activation and activation gradient between training stages as one byte per value and one scale per 32 values: 0.53 of bf16's bytes, 0.28 of float32's.
Per block rather than per token because a pretrained model's massive activations made per-token scaling cost +0.028 held-out loss (D32, revised 2026-09-28).
Inference ignores it, so a generated answer stays exact.
The job, its assignment and its row all carry the field, the dashboard shows "Between stages: int8", and the plan's `activation_bytes` and `slowest_boundary_seconds` report what is actually sent.
Measured before it was offered: held-out loss within the noise floor of a plain run for pre-training from scratch and for LoRA on a 1.7B nf4 base, at 4 and 6 stages (`DECISIONS.md` D32, `scripts/ops/bench_boundary.py`).
Off by default until a timed two-laptop Wi-Fi run agrees.

## Late groups and Adam's moments (D33, O4)

    POST /api/v1/jobs  {"inner_moments": "keep" | "reset", ...}

`keep` (the default) carries each stage's Adam moments across an ordinary outer sync; `reset` drops them on every sync, which is what every job did before D33 and is O4's control arm.
A re-seed drops them either way: `GET .../sync/{step}` then answers with `x-dscp-reseed: 1`.

A stage uploading for an outer step that already closed without its group gets `{"accepted": true, "late": true, "staleness": s, "closed": false}`, and its upload is folded into the next close at `w(s)/G`.
Past 4 steps, or when the weights it started from are no longer kept, it gets `{"accepted": false, "reseed": true, "reason": ...}`.
The close that merges or refuses it reports `late_merged` and `late_refused`.
A stage that was merely slow, while its group made the step, still gets `"reason": "already closed"`.
`x-dscp-outer-step` on the sync download is the step the weights are from, which is later than the one asked for when the group fell behind; the trainer labels its next upload by it.

## Fewer bytes at each outer sync (D34)

    POST /api/v1/jobs  {"sync_codec": "none" | "int8", ...}

`int8` sends each stage's outer-sync upload and the slice it downloads as int8 blocks in D32's layout (`name` as I8, `name~scale` in the weights' dtype): 0.53 of bf16's bytes each way.
The global weights are averaged and stored at full precision; only the wire is int8. The trainer decodes whatever arrives, so a download needs no setting.
Measured inside the noise floor of a plain run (`DECISIONS.md` D34). Off by default.

## Where the time went (D38)

Every stage keeps a time account of its own main thread, and the job carries it.

    GET /api/v1/jobs/{id}
      progress.stages[i].account   seconds over the run, once the stage is done:
          {"compute_s", "codec_s", "wire_s", "wait_s", "disk_s", "eval_s", "wall_s", "unaccounted_s"}
      progress.outputs[i].account  milliseconds of one generated token on the first stage:
          {"compute", "codec", "wire", "wait"}

| part | what it is |
|---|---|
| `compute` | the stage's own layers, loss, backward pass and optimizer update |
| `codec` | a boundary tensor to bytes and back (D32), with the copy between the card and the host |
| `wire` | blocked while a frame's bytes were arriving, or while the outbox was full |
| `wait` | blocked before the peer had sent anything, and at the barrier of an outer sync |
| `disk` | checkpoints and outer-sync files |
| `eval` | the held-out pass |

The parts do not overlap, so they add: `unaccounted_s` is the wall clock less their sum, and is what says whether the account covers the loop.
The trainer's `step` event carries the same four as `account`, in milliseconds, beside `ms`, on one step in ten.

**`wire` is bytes in flight.**
The latency of a small frame shows as `wait` at the end that is waiting for it, because one end cannot tell a slow link from a slow peer.
The other end's account says how long it was busy; the difference is the link.

**`compute` and `codec` end on a synchronize** on a GPU, or the card's work would be charged to whatever blocks on it next.
That costs something: up to 2.3% of a training step, measured on node-a against a loop that never waits for the card.
So a training loop does it on one step in ten, those are the steps whose event carries an `account`, and the run's totals draw the line between compute and codec where those steps did.
The other parts, and compute and codec together, are exact on every step.
Decoding settles every token: its blocks end on a copy to host or a sample, which wait for the card anyway.
`DSCP_TIME_ACCOUNT=0` in a worker's environment turns the account off, synchronizes included, and `account` is then empty; `DSCP_TIME_ACCOUNT_EVERY=1` settles every step, for measuring.

## A served model, in OpenAI's shape (Q2)

A model split across the pool answers at the coordinator's own address, in the shape every client already speaks.

    POST /api/v1/jobs   {"model_name", "config", "dtype", "seq_len", "mode": "generate", "serve": true}
    GET  /v1/models
    POST /v1/chat/completions   {"model", "messages", "stream", "max_tokens", "temperature", "top_p", "stop", "seed"}

A serving job is placed like any generation job and then stays loaded until it is cancelled (`DELETE /api/v1/jobs/{id}`).
`/v1/models` lists the models with a serving job that has not ended; `model` in a request is that job's `model_name`.
Each says whether it can answer now in `status` (I17): `ready` once its first stage has asked for a request since it was placed, which it does only when loaded and idle; `loading` while placed and not yet asking; `asleep` while hibernating; `waiting` with no machines yet.
A request to a model that is not ready still waits for it, as one queued through a re-placement does (I3).
`seq_len` is the context the placement is sized for, prompt and answer together: a longer prompt is refused with 400 `context_length_exceeded`, and `max_tokens` is cut to what is left.
The job's JSON carries `serve`: `{slots, context, answering, waiting}`, the conversations it takes at once, their length, how many a stage is answering now and how many wait for a row (F11); null on any other job.

Point a client at it by changing the base URL:

    from openai import OpenAI
    client = OpenAI(base_url="http://<coordinator>:47615/v1", api_key="<a key, from Chat or dscp coordinator key add>")
    for chunk in client.chat.completions.create(model="SmolLM2-360M-Instruct", stream=True,
                                                messages=[{"role": "user", "content": "Hello"}]):
        ...

| | |
|---|---|
| key | a person's own (below), or the operator token; on a pool with authentication off, none is asked for |
| prompt | the model's own chat template; a model without one gets a plain `role: content` transcript |
| defaults | `temperature` 0.8, `top_p` 0.95 (llama.cpp's, not OpenAI's 1 and 1), `max_tokens` 512 |
| `temperature: 0` | greedy; with a `seed`, any temperature repeats |
| `stop` | up to four strings of at most 256 characters each, more is refused; neither a stop string nor the first half of one is ever sent |
| `finish_reason` | `stop` or `length` |
| `stream_options.include_usage` | a last chunk with `usage` |
| refused with 400 | `n` above 1, `tools`, `tool_choice`, `functions`, `logprobs`, `response_format` other than text, a non-empty `logit_bias`, `top_k`, `min_p`, and image or audio parts: an answer that silently ignored them would be a client waiting for something that never comes |
| errors | OpenAI's `{"error": {"message", "type", "param", "code"}}`; 400 `invalid_request_error` naming the `param` for a body its models refuse (`max_tokens` above 8192, say), 401 `invalid_api_key`, 404 `model_not_found`, 429 `queue_full` or `insufficient_quota`, 504 when no stage took the request in 300 s or went silent for 120 s |

### A key per person, a fair queue, a day's quota (Q4)

    dscp coordinator key add <name> [--daily-tokens N]     prints the key, once
    dscp coordinator key list
    dscp coordinator key revoke <id>

    POST   /api/v1/keys   {"name", "daily_tokens": 0}   -> {"key_id", "name", "key", "daily_tokens"}
    GET    /api/v1/keys                                 -> each key's name, limit, and use today and in all
    DELETE /api/v1/keys/{key_id}

The three routes take the operator token; the command is those routes, asked of the coordinator on this machine.
A key opens `/v1/*` and nothing else, so it is what a classmate is handed, not the operator token.
Only its SHA-256 is stored: the key is in the answer that made it and nowhere after, not in the database and not in a log.

**Revoked is refused at once.**
The next request with the key is 401, on a pool with authentication off too, and whatever the key had waiting or in progress ends: the client is told, and the stage stops as it does for a hang-up.

**The next row goes to whoever is being answered least**, then to whoever has waited longest for a turn, and only then to the oldest request.
One person's script with fifty requests queued holds no more rows than a person with one, once the second arrives.
A person may have 16 requests waiting and a model 256; past either the answer is 429 `queue_full`, and the first limit is what keeps one person from being the reason everybody else meets the second.
On a pool with authentication off, where no key is asked for, the machine asking is the person: the queue is fair between addresses (the address is not logged).

**`daily_tokens`** is prompt and answer tokens in a UTC day, counted when a request is answered, including one whose client hung up.
With none left the answer is 429 `insufficient_quota`; with some left `max_tokens` is cut to it.
A request holds its `max_tokens` of the day from when it is admitted until it is answered, and what it did not use comes back then (all of it when it is never answered), so requests sent at once share what is left: a key with 1,000 left that sends four of `max_tokens` 1,000 gets one answered and three 429s.
A prompt is not counted until it has been read, so the last request of a day can pass the limit by its own prompt.

### An adapter the pool trained, attached for one conversation (Q5)

    GET  /v1/models                  lists each served base, and `<base>:<adapter>` for every finished LoRA job over it
    POST /v1/chat/completions        {"model": "SmolLM2-360M-Instruct:a82702c11f76", ...}
    GET  /api/v1/jobs/{serving job}/adapters/{adapter}?node_id=     for a stage of the serving job

`<adapter>` is the id of a LoRA job that is done, trained over a model of the served base's name.
An adapter whose job read a private dataset answers only the key the job names as `submitter_id`, and the operator token (D42); to anyone else it is not listed and a request naming it is a 404.
The base stays loaded as it is; the adapter is an addition made **per row** of the batch (`daemon/models/attach.py`), so in one pass some conversations are answered through one adapter, some through another and some by the base alone.
That is what lets one placement serve everybody's adapters: merged into the weights, each would need a loaded model of its own.

A stage fetches an adapter the first time a request names it: the whole model's adapter, of which it takes the keys for its own layers, checked by digest like every transfer (N3).
Every stage starts its fetch when the first stage takes the request, not when the request reaches it, and the request waits on its own (up to 120 s) while every other conversation goes on; each stage keeps 16 adapters and drops the one unused longest.
A name that is not a finished adapter over that base is 404 before anything is queued; one that cannot be fetched or does not fit the model is refused with 502, by whichever stage found out.
A later stage still fetching 10 s after the first stage had its copy refuses that one request with 502 and goes on fetching, so asking again works (I5).

The chat page (`/chat` on the coordinator) lists the same models, takes a person's key, and streams; its Stop hangs up, which is what ends the answer on the stages.
The Jobs page's form has *Serve it* beside *Fine-tune it*, with how many conversations at once and the context, so serving a model needs no `curl`.

**How a request travels.**
A worker dials out and is never dialled (D36), so the first stage's supervisor asks for work: `GET /api/v1/jobs/{id}/requests?node_id=`, held open up to 20 s, when its trainer says it is free.
The pieces of the answer come back on the progress reports the supervisor already sends, as `token` and `answered` events, sent at once rather than every two seconds.
They go to the client that asked and are not the job's progress: nothing about a conversation is stored, on the coordinator or in the audit trail.
Only the stage that took a request may speak for it.
The sampling settings travel down the pipeline with the request, because the last stage is the one that draws the token.

**An idle model stays alive by asking.**
Nothing reports while nobody is talking to a model, and the dispatcher reads 120 s of silence as a stalled job; the first stage's ask for the next request is what it hears instead.

**A client that hangs up stops the pipeline.**
The reply to the next progress report names the request in `dropped`, the supervisor leaves a marker, and the trainer ends the answer with `finish: cancelled` at the next token.

**Several conversations to a pass (Q3).**
`batch` on a serving job is how many conversations it holds at once, and `seq_len` how long each may grow.
Every stage keeps one key-value cache with a row per conversation at fixed addresses (`SlotCache`, `daemon/models/generate.py`), so a pass is either one conversation's prompt or one token for every conversation that is talking.
A request past `batch` waits for a row; two groups serving one model share the queue, since each asks only while it has a row free.

The first stage decides which row a request gets and where each row is writing, and says so on every pass, so no other stage keeps a length that could disagree.
Because the position is named each time, a length can move back: nothing is erased, the next pass names an earlier position and what lay beyond it is masked, then overwritten (what a draft model's rejected guesses need, Q6).
The planner charges a generation job one sequence of activations and logits and `batch` caches; it used to charge `batch` whole sequences of both, which refused plans that fit.

An answer decoded beside others is the same computation in a different batch shape, and in bfloat16 the last bits differ: a greedy answer can part from the one it would give alone, a few hundred characters in.
In float32 on the test models it is identical, which is what `tests/unit/test_generate.py` holds it to.

The batch is not split into a cohort per stage.
That pays only where a pass costs more with more rows in it, and on the model measured it does not (16.3 ms alone, 17.7 ms with eight); the time account on each `answered` event is where that would show.

## Shards, adapters and checkpoints: checked, and continued when cut (N3)

The three uploads (`POST /jobs/{id}/sync/{n}`, `/sync/{n}/share`, `/jobs/{id}/adapter`) and the two downloads (`GET /jobs/{id}/sync/{n}`, `/jobs/{id}/resume`) move files of hundreds of megabytes over links that stop more often than they corrupt.

    POST .../sync/{n}?node_id=...        x-dscp-sha256: <digest of the whole file>
      -> 200  as before, once the body hashes to the digest
      -> 422  it does not; nothing was kept and nothing was recorded
    POST ... same route, no body         x-dscp-sha256: <digest>, content-range: bytes */<total>
      -> 200  {"held": <bytes kept from a try that was cut>}
    POST ... the rest of the file        x-dscp-sha256: <digest>, content-range: bytes <held>-<total-1>/<total>
      -> 200  as before; the digest is checked over the whole file
      -> 409  {"detail": {"held": n}} when it continues from anywhere but what is held

    GET .../sync/{n}, GET .../resume     -> x-dscp-sha256: <digest of the whole file>
                                            and 206 for the rest when asked by Range

`GET .../resume?node_id=` from a machine the plan names is that stage's part of the checkpoint: its own blocks, every tensor of no block, and the file's metadata (T12).
`node_id` is the token's, and the checkpoint goes to a stage of the job and to a Tier 1 verifier and to nobody else: 403 otherwise (D2, D56). A private job's goes to Tier 1 machines only (D12).
Cut again at every ask into the same bytes, so the digest holds across a Range.

A body is written beside its destination under a name made from the digest and takes the destination's name only once it has hashed, so a merge or an outer step never reads a file that is short or altered.
One part is kept per destination: a part for other bytes is removed when a new upload starts.
Asking what is held takes the part away from a request still writing it, so two connections never append to one file.
A sender that declares no digest is handled as before, in one try.
The worker refuses a download that comes with no digest, and fetches from the start, once, when a part it kept turns out to be of another file.

## The artefact's config

`GET /api/v1/jobs/{id}/adapter/config` serves what loads beside the artefact: `adapter_config.json` in PEFT's schema for a LoRA job, and for a `pretrain` job the model's own `config.json` as it was submitted, with `torch_dtype` set to the precision the job trained in.
Put it beside `model.safetensors` and `AutoModelForCausalLM.from_pretrained(dir)` loads the model; the tokenizer is the one of the model the config came from.
A pre-training job submitted before this was recorded answers 409.


---

# The inference era

Superseded by `/api/v1` for anything to do with training, and still served: `daemon/main.py`
mounts both, the 444 tests in `tests/integration/test_api.py` cover this half, and
`GET /credits` still answers.

Nothing in the training system calls any of it. `docs/AUDIT.md` has the full account.

In a pool with a secret, what changes the node, stops it or runs its model takes the operator token (`DSCP_OPERATOR_TOKEN`, which `daemon/cli.py` sends): `PATCH /config`, `POST /peers/refresh`, `DELETE /peers/{node_id}`, `POST /inference`, `POST /inference/stream` and `POST /shard`.
`POST /node/stop` is also taken from the machine itself, and never on the word of `X-DSCP-Node-Id`.
The reads stay open; `tests/integration/test_route_owners.py` holds the table.

**API surface (complete):**
- `GET /version` - machine-readable build info (version, python, platform, arch, git_commit, api_endpoints count, uptime_seconds, node_id)
- `GET /health` - node info + readiness + hardware + shard_count + inference_history_count + avg/p50/p99 inference latency + shard avg/p50/p99 latency + inference_timeout_s + tracker_node_count + min_peers + spot_check_pass_rate
- `GET /live` - liveness probe (always 200)
- `GET /ready` - readiness probe (200 when model loaded + peers met)
- `GET /metrics` - JSON metrics (GPU/CPU/RAM/credits/tasks/shard_count/inference_history_count/min_peers/inference_timeout_s/inference_p50_p99/shard_p50_p99/spot_check_pass_rate)
- `GET /metrics/prometheus` - 28+ gauges/counters; avg/shard_avg always-on; p50/p95/p99/min/max (inference + shard) conditionals; readiness + active_callers always-on; live config gauges (min_peers, max_concurrent_tasks, price_per_gpu_second, inference_timeout_s, rate_limit_enabled)
- `GET /peers` - DHT peer list with routing_score + tracker diagnostics; ?min_vram=N, ?max_latency=MS, ?max_failures=N, ?min_reliability=R filters; ?sort=routing_score|vram|latency (default routing_score desc)
- `GET /peers/summary` - compact swarm health: peer_count, avg_vram_free_gb, best/worst routing-score peer, degraded_count (?degraded_threshold=R default 0.8); registered before /{node_id}
- `GET /peers/{node_id}` - single peer info + routing_score (404 if unknown)
- `DELETE /peers/{node_id}` - evict peer from routing tracker
- `POST /peers/refresh` - force immediate DHT peer discovery; returns count + previous_count + peers_updated
- `GET /tracker/scores` - PeerTracker diagnostics; ?min_reliability=R, ?max_latency=MS, ?max_failures=N filters; ?sort=reliability|latency|failures (default reliability desc); best_node + worst_node + swarm_avg_latency_ms + swarm_avg_reliability; per-node: avg/p50/p99/min/max/total_latency_ms + sample_count
- `GET /models` - supported models + VRAM/layer info
- `GET /config` - sanitized node configuration; shows live _state values (min_peers, max_concurrent_tasks, inference_timeout_s, price_per_gpu_second)
- `GET /config/schema` - JSON array: patchable fields with type, minimum/enum, description, current live value (8 fields)
- `PATCH /config` - live-update max_requests_per_minute (ge=1), max_concurrent_tasks (ge=0), min_peers (ge=0), log_level, rate_limit_enabled, inference_timeout_s (gt=0), price_per_gpu_second (gt=0)
- `GET /credits` - ledger statement + by-caller breakdown
- `GET /rate-limit/status` - slot usage per caller or all active callers
- `GET /shard/stats` - total shards served + all-time avg + recent_avg/min/max/p50/p95/p99 latency + recent_window + caller_count + top_model + top_caller; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS scope ring-buffer recent_ stats (all-time stats global)
- `GET /shard/history` - ring buffer of last 50 shard executions + top_model + top_caller on filtered result (?limit=N, ?since=<ts>, ?caller=SUBSTR, ?model=SUBSTR, ?layer_start=N, ?layer_end=N, ?min_latency=MS, ?max_latency=MS, ?sort=newest|oldest|latency_asc|latency_desc)
- `GET /shard/history/by-caller` - count + top_model + avg/p50/p95/p99/min/max/total latency grouped by caller_node_id (?min_count=N, ?since=TS, ?model=SUBSTR, ?caller=SUBSTR filters; ?sort=count|latency; sorted by count desc)
- `GET /shard/history/by-hour` - time-series: count + count_pct + caller_count + model_count + top_caller + top_model + avg/p95/p99/min/max/total_latency_ms per hour bucket (?hours=N window; ?caller=SUBSTR, ?model=SUBSTR, ?since=TS filters; total_in_buffer in response)
- `GET /shard/history/by-model` - count + top_caller + avg/p50/p95/p99/min/max/total latency grouped by model_name (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; registered before /export)
- `GET /shard/history/minimal` - lightweight poll: shard_id/caller_node_id/latency_ms/timestamp only (?limit=N, ?model=SUBSTR, ?caller=SUBSTR, ?since=TS; registered before /export)
- `GET /shard/history/export` - full shard ring buffer as NDJSON (oldest first; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters)
- `GET /diagnostics` - consolidated snapshot (version, uptime, readiness, tasks, peers, shards, inference avg/p50/p95/p99/min/max + shard avg/p50/p95/p99/min/max, min_peers, rate_limit_enabled, rate_limit_max, active_callers, inference_timeout_s, spot_check_pass_rate, active_tasks_pct, top_model, top_caller, jobs_by_status)
- `GET /diagnostics/minimal` - low-overhead snapshot (readiness, active_tasks, peer_count, min_peers, network_ready, node_id, shard_count, inference_history_count - no DB/ring-buffer scans)
- `GET /network/summary` - swarm-centric snapshot: peers sorted by routing_score, best_peer, network_ready, swarm_avg latency/reliability, min/max_reliability_peer, total_inference_jobs, total_shards_served, inference/shard p50/p95/p99/min/max, spot_check_pass_rate, top_model, top_caller, model_count, caller_count, jobs_by_status, total_vram_free_gb
- `GET /inference/history` - ring buffer of last 100 completed jobs + top_model + top_caller on filtered result (?limit=N, ?model=SUBSTR, ?since=<ts>, ?status=passed|failed|unchecked, ?node_path=SUBSTR, ?caller=SUBSTR, ?min_latency=MS, ?max_latency=MS, ?sort=newest|oldest|latency_asc|latency_desc)
- `GET /inference/history/by-hour` - time-series: count + count_pct + caller_count + model_count + top_model + top_caller + avg/p95/p99/min/max/total_latency_ms + spot_check_count + spot_check_pass_rate per hour bucket; ?hours=N, ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters; total_in_buffer in response
- `GET /inference/history/by-model` - count + top_caller + avg/p50/p95/p99/min/max/total latency + spot_check_count + spot_check_pass_rate per model (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR)
- `GET /inference/history/by-node` - count + top_model + top_caller + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per pipeline node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; total_in_buffer in response)
- `GET /inference/history/by-caller` - count + top_model + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per caller_node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; total_in_buffer in response)
- `GET /inference/history/by-status` - count + count_pct_* + caller_count_* + model_count_* + avg/p50/p95/p99/min/max/total latency per spot-check status; top_model_*/top_caller_* flat keys (?since=TS, ?model=SUBSTR, ?caller=SUBSTR filters; total_in_buffer in response)
- `GET /inference/history/minimal` - lightweight poll: job_id/model/status/latency_ms/timestamp only (?limit=N, ?model=SUBSTR, ?caller=SUBSTR, ?since=TS; registered before /{job_id})
- `GET /inference/history/export` - full ring buffer as NDJSON (oldest first; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters)
- `GET /inference/history/{job_id}` - single job lookup from ring buffer (404 if expired)
- `GET /inference/stats` - aggregate analytics (count, avg/p50/p95/p99/min/max/total latency, spot_check_pass_rate, jobs_by_model, jobs_by_caller, jobs_by_status, top_model, top_caller); ?model=, ?caller=SUBSTR, ?since=TS scope to subset
- `GET /inference/stats/by-caller` - count + top_model + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per caller_node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /inference/stats/by-node` - count + top_model + top_caller + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per pipeline node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /inference/stats/by-hour` - time-series: count + count_pct + caller_count + model_count + top_model + top_caller + avg/p95/p99/min/max/total_latency_ms + spot_check_count + spot_check_pass_rate per bucket; ?hours=N, ?model=, ?caller=SUBSTR, ?since=TS filters; total_in_buffer in response
- `GET /inference/stats/by-model` - count + top_caller + avg/p95/p99/min/max/total latency + spot_check_count + spot_check_pass_rate per model (?min_count=N, ?since=TS, ?model=SUBSTR, ?caller=SUBSTR, ?sort=count|latency; invalid → 422; total_in_buffer in response)
- `GET /inference/stats/by-status` - count + count_pct + caller_count + model_count + avg/p50/p95/p99/min/max latency per spot-check status (?since=TS, ?model=SUBSTR, ?caller=SUBSTR filters; total_in_buffer in response)
- `GET /inference/stats/summary` - one-shot monitoring snapshot: count, avg/p50/p95/p99/min/max/total latency, spot-check pass rate, top_model, top_caller, active_callers, jobs_by_status; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters
- `GET /shard/stats/by-caller` - count + top_model + avg/p95/p99/min/max latency per caller_node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /shard/stats/by-hour` - time-series: count + count_pct + caller_count + model_count + top_caller + top_model + avg/p95/p99/min/max latency per bucket (?hours=N, ?caller=, ?model=SUBSTR, ?since=TS filters; total_in_buffer in response)
- `GET /shard/stats/by-model` - count + top_caller + avg/p50/p95/p99/min/max/total latency grouped by model_name (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /shard/stats/summary` - one-shot shard monitoring: count, avg/p95/p99/min/max latency, top_caller, top_model, total_shards_served; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters
- `GET /network/peers` - raw peer list (no tracker enrichment; ?min_vram=, ?sort=vram, ?limit=N)
- `POST /inference` - single-turn inference (returns job_id); rate-limited, concurrent-capped
- `POST /inference/stream` - SSE token streaming (per-token idle timeout)
- `POST /shard` - raw layer execution (pipeline dispatch); records to shard_history
- `POST /node/stop` - graceful SIGTERM, from this machine or with the operator token
- `WS /ws/metrics` - live GPU metrics (2s frames)

**Dashboard layout (3-row grid):**
- Row 1: NodeCard (SWR 2s → /metrics, SWR 10s → /health) | GpuSparkline (WS → /ws/metrics, Recharts) | PeerList (SWR 5s → /peers)
- Row 2: InferenceHistory (SWR 5s → /inference/history?limit=10, spot-check badges) | TrackerPanel (SWR 10s → /tracker/scores, reliability progress bars) | DiagnosticsPanel (SWR 30s → /diagnostics, uptime/role/tasks/peers/latency avgs/min_peers)
- Row 3: InferenceStats (SWR 10s → /inference/stats; avg/p50/p95 bars; spot-check pass rate bar; by-model breakdown)




## Authentication (#27)

**Off unless a secret is set, and `/health` says which.** A pool that has not been given one keeps
working, because turning this on silently would lock every existing deployment out of its own
orchestrator on upgrade.

    DSCP_ENROLMENT_SECRET=...    the one thing a person types when installing a worker
    DSCP_OPERATOR_TOKEN=...      for the dashboard and the CLI

Three roles, because there are three kinds of caller:

| | credential | may |
|---|---|---|
| enrolment | the shared secret | `POST /workers/register` and `POST /devices/enrol`, and **nothing else** |
| an invited machine | an invitation, until it expires | `POST /devices/enrol` only, at the invitation's tier (below) |
| a worker | the token that register returns | heartbeat, its own assignment, its own progress and adapter, fetch a corpus or a checkpoint |
| an operator | the operator token | submit, cancel, evict, download the artefact, upload a corpus, tick |

A worker token is **bound to the `node_id` it was minted for**, and that binding is the point: a
token stolen from one laptop cannot heartbeat as an anchor, report progress on another machine's
stages, or upload over its adapter - all of which are the same request with a different name in
it. Those answer **403**, not 401, because the caller is authenticated and simply is not that node.

Tokens are HMACs, not rows: a pool of laptops re-registers constantly, and a table of live
credentials is state to keep, restore and expire. The signing salt is random per process, so an
orchestrator restart rotates every credential - which sounds harsh and is not, because workers
already re-register when told they are unknown. `DELETE /workers/{id}` revokes immediately by
bumping that node's epoch.

### Joining by invitation (D36)

The shared secret is the wrong thing to hand a room of students: it never expires, it is the same for a lab server and a laptop, and the machine that holds it declares its own tier.
An **invitation** is what a person is handed instead.

| | |
|---|---|
| `POST /invites` `{tier, ttl_s}` | operator. Returns `link`, `code`, `expires_at`. A day by default, a week at most |
| `POST /invites/claim` `{code}` | open, ten tries a minute per address. Returns the `link` the code stands for |
| `GET /pool` | open. `pool_id`, `name`, `public_key`, `secured` |
| `POST /pool/prove` `{nonce}` | open, rate limited. A signature over `DSCP-POOL-V1:<nonce>`; the nonce must be 16 to 128 hex characters |

Both `POST /invites` and `GET /pool` return `words`, the four-word pool fingerprint a person compares on both screens after linkless discovery.

The link is `http://<address>:<port>/join#dscp1,p=<pool id>,o=<port>,a=<address>+<address>,t=<invitation>`.
It is one shell word (nothing in it needs quoting), it opens in a browser as the coordinator's own join page, and its fragment never reaches a server.
`pool_id` is `blake2b(public_key)`, the derivation a device uses, so a joining machine checks whoever answers against the id in its link before it presents anything.

An invitation is an HMAC over its expiry and its tier, keyed from the pool's key, so it survives a coordinator restart and cannot be edited from a contributor's into an anchor's.
It buys exactly one thing, **`POST /devices/enrol`**, and less there than the secret does:

- the device's tier is the invitation's, whatever the request says;
- the name has to be free: one already held by another device, or by a machine registered with the secret, answers **409**, because the token returned is bound to that name and registration under a name sets the address its peers dial.

Presented at `POST /workers/register` an invitation is refused.
A machine that joined this way registers with the token its key bought (from `enrol`, or from `/devices/resume` after a restart rotated it), and its tier is then read from its device record, not from the request.
`POST /devices/{id}/tier` changes that record and revokes the machine's token, so the change holds from its next heartbeat.

What the proof is worth by itself: over plain HTTP it stops a stale address, a second coordinator on the same network and a typo, and somebody able to rewrite traffic between the two machines can relay it.
Over the sealed port (*Sealed*, above) the same key is what the TLS handshake is checked against, and that relay is closed.
The secret still works exactly as it did, for a lab fleet imaged with it in a unit file.

### The data plane

The handshake is **mutual** since D28: the listener answers with the same proof, so a dialler that
reached the wrong machine on a shared wire skips that candidate instead of failing the stage, and a
connection that fails the handshake is closed without ending the listener. Mixed trainer versions
across a boundary therefore do not connect - `deploy.sh` moving the trainer with the binary is
what keeps them in step.

`srv.bind(("0.0.0.0", port))` with no check meant **whoever reached 47600 first was the upstream
stage**. Now each end proves it holds the boundary's token, and the listener refuses anything else
before reading a single tensor.

**The token is one boundary's** (D79, since 2026-11-09): `wire.link_key`, an HMAC keyed from the
pool's data-plane key over `dscp-link:<job>:<group>:<boundary>:<upstream node>:<downstream node>`.
The coordinator makes it and sends each stage only its own two, as `link_up` and `link_down` in the
assignment; the worker hands them to the trainer as `DSCP_LINK_UP` and `DSCP_LINK_DOWN`, never on its
command line. Until then every stage was sent the pool's key and derived a token from the job and
group, so any enrolled machine holding a stage of any job could derive every other job's.

**The token itself is never sent** (since 2026-10-05; until then each end showed it to the other,
so watching one connection was enough to be a stage of that job afterwards). The dialler sends a
nonce; the listener answers with its own and a MAC over both, keyed by the token, under the name
`listen`; the dialler answers with the same under `dial`. What crosses the wire is good for that
connection only (`wire.hello_dial`, `wire.hello_listen`).

    dialler  -> {"node_id", "nonce", "key"}             32 hex characters; an X25519 public key, or ""
    listener -> {"node_id", "nonce", "key", "proof"}    HMAC(token, "dscp-hello:listen:<d nonce>:<d key>:<l nonce>:<l key>")
    dialler  -> {"proof"}                               the same under "dscp-hello:dial:"

### Sealed links

**Every frame after the greeting is sealed** when both ends offered a key (since 2026-10-05).
The two keys make a secret (X25519), and each direction's key is
`HMAC(token, "dscp-seal:<role>:<d nonce>:<d key>:<l nonce>:<l key>:" + secret)`, so it is this
job's, this connection's, and gone when the connection is.
A sealed frame is an ordinary frame (`!QBI`) whose kind has `0x80` set and whose payload is
ChaCha20-Poly1305 over the payload it would have carried, sixteen bytes longer. The nonce is the
count of frames sent in that direction; the kind byte is the associated data. A frame that is
changed, replayed, dropped, moved or sent in the clear fails as a `WireError` and ends the link,
as a bad checksum does (`wire.Seal`, `tests/unit/test_seal.py`).

- **Both ends say which it is.** The `path` event carries `sealed`, and each of a job's
  `progress.boundaries` has `sealed`: true only while no end has said otherwise. The job's page
  writes `not encrypted` beside a link that is not.
- **An end with no cipher offers `""`** and the link runs in the clear. The offer is under the
  proof, so taking it out of a greeting fails the greeting; it cannot be done from the path.
- **The cipher is `cryptography` in the trainer's runtime.** `provision` installs it, and adds it
  to a runtime that lacks it without rebuilding; an agent does the same at start, and a machine
  where that fails says `links-unsealed`.
- **`DSCP_SEAL=0`** in a trainer's environment turns its offer off. It is there to measure what
  the seal costs (`scripts/ops/bench_wire.py`), and a pool run that way says so on every link.
- **No token, no seal.** An orchestrator run by hand with no secret hands out no job token, so
  there is no greeting to carry a key.

A file sent between groups at a peer outer sync (`worker/src/peer.rs`) is sealed too.
Its greeting carries a random `salt` and the sender's X25519 key for this file alone, both under
the proof; the receiver answers `e`, its own key for the file and `HMAC(token, "dscp-sync-answer:<greeting>:<its key>")`,
or `x` for a greeting it refuses, and the sender checks that before a byte of the file. The key is
`HMAC(token, "dscp-sync-seal:<greeting>:<what the two keys make>")`, and the file crosses in pieces
of 8 MiB, each sealed under its number. Since 2026-10-08 a recording does not open for whoever
learns the token later. A connection's file is written under a name of its own until it is whole and
checked, so a second connection for the same file, or a greeting replayed off the wire, cannot cut
it short or remove it.

Derived rather than distributed: every stage of a group is handed the same `job_id` and
`group_id`, and both ends of a boundary are in the same group, so this needs no extra field on the
wire and no second channel to leak. The value it is derived from arrives on the assignment, which
a worker only receives after proving which node it is.

A peer that passes can still send whatever it likes, sealed or not: the seal says the bytes are
that peer's, not that they are right. That is what the bounded decoders are for.

### What this does not do

A link is sealed only when both its ends have the cipher (*Sealed links*), and the coordinator
still sees every result. A machine's requests of `/api/v1` have a ceiling
(*A machine's share of the API*), which stops a loop and is not a quota on work.
Enrolment is a single shared secret, so a worker that leaves with it can rejoin until it is
rotated.
The same holds for a machine that joined by invitation: `DELETE /workers/{id}` revokes its token, and its key buys another at `/devices/resume`, so eviction removes it from a plan and does not keep it out.
Refusing a device for good is built via `POST /api/v1/devices/{id}/refuse` (and CLI `dscp coordinator refuse <machine> [why]`), recording refusal on the device and rejecting enrol, resume, and register.

## Wire + Wi-Fi (D28)

`POST /workers/register` takes `endpoints`: up to 16 of `{addr, kind, iface, mbps}`, where `kind`
is `wired`, `wireless`, `tunnel` or `other` and `addr` carries **no zone** - a zone is an interface
index on the machine that sent it and means nothing anywhere else. A malformed entry refuses the
whole registration with 422, because a worker sending one has a bug. The reply adds `probe_token`,
which the worker's probe listener checks and its prober presents.

An assignment's `upstream` or `downstream` link adds `candidates`: the listening stage's addresses
in the order to try them, each `{addr, port, kind, link_local}`. `dial` is still set, to the first
candidate a worker without zones can use, for a worker too old to read the list.

`POST /workers/link` takes optional `via_addr` and `via_kind`: which of `dst`'s addresses the
measurement reached. The next assignment between that pair puts that address first.

`POST /jobs` with `mode: "generate"` takes `prompts` (up to 256, each under 16,000 characters),
`max_new_tokens` (1-4096) and `temperature` (0 is greedy). Prompts on any other mode are refused
rather than ignored. Answers arrive in `progress.outputs`, one per prompt in prompt order, with
`tokens`, `ttft_ms` and `tok_s`.

Which path each link took: every entry of `progress.stages` carries `links`, keyed by side
(`upstream`, `downstream`), from the trainer's `path` event (`role`, `peer`, `via`, `link_local`).
`progress.boundaries` merges both ends of each pipeline boundary into one entry:
`{group, boundary, nodes: {upstream, downstream}, via, cable}`, where `cable` is true when either end
saw a link-local peer or the dialler chose a `wired:` candidate. Kept across a restart.

`design/HYBRID_NETWORK.md` has the rest: how the list is ordered, how link-local zones are added,
what the probes send.
