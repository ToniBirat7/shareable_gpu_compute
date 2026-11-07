# Backlog: every open defect, in the order to fix it

**Status, not history.**
This is the list to work down, one item at a time, from the top.
It was built on 2026-11-03 from six read-only audits of master `56852ce` (one per area) and the evening's own findings.
The full reports, with every scenario and quoted line, are in [`research/AUDIT_2026-11-03.md`](research/AUDIT_2026-11-03.md).

How to use it:

- Take the highest open row.
- Reproduce it first, as close to the real trigger as possible (the real binary, the real coordinator, a namespace), then write the test that is red without the fix.
- When it is fixed, change its status to `Fixed <commit>`, and say whether it was reproduced or only traced.
- A row whose fix needs a decision changed in [`DECISIONS.md`](DECISIONS.md) waits for the owner's word; say so in its status.

IDs name the area: **W** worker supervisor, **D** coordinator, **T** training and data, **I** inference, **U** web and desktop UI, **S** install and discovery, **M** the evening's own findings.
Two IDs on one row are the same defect found from two sides.
"Traced" means followed through the code; "reproduced" means seen happen.

Severity: **P0** crash, data loss or a hole that destroys data; **P1** wrong behaviour a person meets or acts on, or a security hole; **P2** robustness, latency, resource use; **P3** maintenance and polish.

## P0

| ID | Where | Defect | Status |
|---|---|---|---|
| M9 | `daemon/coordinator.py` | The shipped coordinator did not serve `/mirror`, where every worker fetches its model; the fetch failed with 404 and has no Hub fallback | Fixed `4ce9148`, reproduced |
| M10 | `daemon/models/mirror.py:125` | Once mounted, the mirror answered 500 to a NUL or a 3,000-character repository id (found by the hostile-input test) | Fixed `bb0cee0`, red in that test |
| S1 | `worker/src/main.rs:1945` | The static agent segfaults on a pool named by hostname (`to_socket_addrs` is glibc's getaddrinfo) | Fixed `371ce51`, reproduced on v0.12.8 |
| W1 | `worker/src/main.rs:3143` | A server-named `job_id` is joined onto paths and then `remove_dir_all`'d: an absolute one deletes that folder | Fixed `81409c6`, reproduced |
| D2, I2 | `daemon/coordinator.py:367` | No request-body cap, and bodies are parsed before any credential check: a multi-GB POST to an open route runs the coordinator out of memory | Fixed `3182b7c`, reproduced (300 MB POST: 83 to 983 MB peak, now 413 at 83 MB) |
| D1 | `daemon/scheduler/jobs.py:4052` | `sync_waiting_for` reads every sync shard into memory under the shared lock, on every 202 poll, every tick and every `GET /jobs` | Fixed `578aafd`, red in a test that forbids reading the bytes |
| T1 | `worker/trainer.py:2902` | Only the last stage skips a non-finite step; earlier stages apply the NaN gradient, and rollback picks the newest spike, not the first | Fixed `2ea4a67` (rollback bound, red in a test) and `3cdbf68` (every stage skips; the rule is tested, the loop is not) |
| T2 | `daemon/models/diloco.py:795,947` | The first outer close averages with no finiteness check; later closes raise in a loop, and the diverged group is never excluded | Fixed `e44e08a`, red in a close of three groups with one NaN |
| T3 | `worker/trainer.py:573` | Multi-stage pre-training of a tied-embedding model (SmolLM2, Llama-3.2, Qwen3-small): the last stage's head is frozen and never synced | Fixed 9f7210b |
| T4 | `daemon/scheduler/jobs.py:5293` | `group_resume` is never cleared on recovery or wake: a group restarts at a stale step with no weights, reported as trained | Fixed `09405f6`, red in a test of the wake |
| T5 | `daemon/scheduler/jobs.py:2587` | The streaming freeze labels a resume file with one step and fills it with shards from other steps | Fixed `fd3903f`, red through the upload route |
| I1 | `daemon/api/openai.py:87` | An out-of-range `seed` raises in the first stage and fails the served model for everyone | Fixed `5846cfa`, red in a test at the door; the trainer's catch is untested |
| U1 | `dashboard/components/theme.tsx:19` | Unguarded `localStorage` in every page's header and no error boundary: a browser with site data blocked gets a blank page | Fixed `496fd14` (reproduced in headless Chromium) and `044a1b8` (desktop boundary) |
| U2 | `desktop/src-tauri/src/agent.rs:108` | A `status.json` that is JSON but not an object panics, and the desktop is built `panic = "abort"` | Fixed `9959be5`, red in a test (the GUI was not launched) |
| S2 | `worker/src/release.rs:54` | The self-update asset is hard-coded to Linux: a Windows or macOS build would replace itself with a Linux binary | Fixed 479bd1f |

## P1

### Security

| ID | Where | Defect | Status |
|---|---|---|---|
| W2 | `worker/src/main.rs:3064` | The job's data-plane secret is on the trainer's command line, readable by any local user | Fixed 3a51710 |
| D4 | `daemon/api/auth.py:144,232,256` | `node_id` is never validated: a dot breaks the token (FQDN and `*.local` hosts re-register forever), and `..` reaches file names | Fixed 6bf8c1d |
| D9, M2 | `daemon/api/server.py` | The documented Docker deployment serves about 60 legacy routes with no credential (`PATCH /config`, `/node/stop`, `/inference`) | Fixed 5a46bf1 (credentials; retiring the app is the owner's) |

### Training correctness

| ID | Where | Defect | Status |
|---|---|---|---|
| T6 | `worker/trainer.py:1244` | A leased stage restarts at position 0 of its lease: a one-group pre-train re-reads the head of the corpus at every wake | Fixed 1b5a192 (scenarios 1 and 2) |
| T6b | `worker/trainer.py:1287` | A rollback's skip is an offset inside the lease: 200 steps against a 20-step lease wraps it ten times, reads epoch e+10's positions, and `group_skip` is never cleared (T6 scenario 3) | Fixed, red in `tests/unit/test_rollback.py` first: the trainer skips no further than its lease's end (`skipped_into_lease`), the skip goes when the group's lease is renewed, released or reclaimed (`_forget_skip`), and the windows retired are the lease's. Unleased runs keep the skip, whose positions are the run's own |
| T7 | `worker/trainer.py:1612` | A microbatch whose windows are all prompt has a NaN loss by design, which triggers a rollback (and T1) | Fixed 75602de |
| T8 | `worker/trainer.py:759,857` | With transformers 5.8.1 the streaming loader cannot load `mixtral`, `qwen2_moe` or `qwen3_moe` (fused expert keys) | Fixed: the streaming loader stacks one tensor per expert into the fused `gate_up_proj` and `down_proj` and renames Mixtral's `block_sparse_moe`, as transformers does on load; red in `test_a_streamed_moe_stage_reads_a_checkpoint_of_one_tensor_per_expert` once accelerate was there. Found with it: the `test-torch` image had no accelerate, so the loader fell back to `from_pretrained` and every streamed-loader test compared it with itself. The Dockerfile pins it now (`docker compose build test-torch`, the owner's call while `/` is short); until then those tests skip and say why |
| T9 | `worker/src/main.rs:3040` | No job can set lr, weight decay, LoRA rank, alpha or dropout: every run is lr 1e-3, no warmup, no decay | Fixed: `lr`, `weight_decay`, `lora_rank`, `lora_alpha` and `lora_dropout` cross all five boundaries and sqlite, at the trainer's own defaults, and the spot check builds the job's adapter rather than rank 8; warmup and the schedule already did (Sprint E). Red in `test_a_job_s_optimiser_and_adapter_reach_the_assignment_and_survive_a_restart`. The submit form does not offer them yet |
| T10, D3 | `daemon/scheduler/jobs.py:2590,2985` | The freeze and artefact assembly read every group's shard bytes under the lock only to test which nodes have one | Fixed `fd3903f` (freeze) and `a93a79e` (artefact), both red with the bytes forbidden |
| W3 | `worker/src/main.rs:2716` | The spot-check verifier fetches the newest checkpoint, not the `weights_at` the challenge names, so honest machines fail | Fixed 6e1af8b |

### Worker supervisor

| ID | Where | Defect | Status |
|---|---|---|---|
| W4 | `worker/src/guard.rs:325` | A pause or battery yield that fires before the trainer starts never stops the trainer that starts afterwards | Fixed c521aa9 |
| W5 | `worker/src/main.rs:3134` | A generate spec over 128 KiB goes in one argv string and fails to spawn on every worker | Fixed cc94d97 |
| W6 | `worker/src/main.rs:2335` | A failure before the trainer starts is only logged; the job later fails as "no stage reported" | Fixed 1ea082a (E2E in a namespace) |
| W7 | `worker/src/main.rs:2988` | `DSCP_MODEL_DIR` is one model's folder in two places and the cache root in three | Fixed 26bcb4f |
| W8 | `worker/src/main.rs:984` | The dial-back check holds the data port every 10 minutes; a stage starting then fails to bind | Fixed 5d28b4e |
| W9 | `worker/src/main.rs:4256` | The trainer's last batch, which holds `done` or `error`, gets one or two POSTs; a blip loses it | Fixed 4627a0a (reproduced in A8 master#2) |
| W10 | `worker/src/main.rs:3214` | Trainer, eval, verifier and fetcher are not tied to the supervisor's life; a killed agent leaves a trainer holding the card | Fixed 356b7c5 on Linux (E2E in a namespace); a Windows job object is S7's |

### Coordinator

| ID | Where | Defect | Status |
|---|---|---|---|
| D5 | `daemon/scheduler/progress.py:370` | One `Infinity`, `NaN` or huge number in a progress event makes every later save of the job fail | Fixed 5ce75b9 |
| D6, I14 | `daemon/api/orchestrator.py:2102,2330`, `daemon/api/openai.py:213` | Async routes take the shared lock and run SQLite on the event loop: one slow lock holder stalls every request | Fixed 9415ae3 |
| D7 | `daemon/scheduler/jobs.py:2751` | The int8 sync slice is quantised while holding the shared lock | Fixed 14230a9 |
| D8, U3 | `daemon/api/events.py:158` | A dropped event subscriber's stream never ends; the page believes it is live and polls at 30 s | Fixed ca25942 |

### Inference

| ID | Where | Defect | Status |
|---|---|---|---|
| I3 | `daemon/scheduler/jobs.py:1147` | A serving job is never re-placed: any stage error or departure ends the service | Fixed f884df6 |
| I4 | `daemon/models/generate.py:292` | Unbounded stop strings cost quadratic time per token and freeze the whole batch | Fixed 29aaeed |
| I5 | `worker/trainer.py:3185` | An adapter that fails to load on a later stage kills the served model; the serial fetch stalls every conversation | Fixed bb2833a |
| I6 | `daemon/models/attach.py:141` | Attaching an adapter to an nf4 base fails a shape check on the packed weights | Fixed b03cf20 |
| I7 | `daemon/api/openai.py:77,143` | `response_format`, `logit_bias` and image parts are silently ignored | Fixed 3cec31e |
| I8 | `worker/trainer.py:3279` | A long prompt's prefill is one frame; above 256 MB it raises `FrameTooLarge` and fails the job | Fixed 8ac2563 (refused at submission) |
| I8b | `worker/trainer.py:3279` | Prefill is one frame, so a served model's context is capped by the wire (16,384 tokens at hidden 8192); chunked prefill would lift it | Fixed 4af0042 |

### Web and desktop

| ID | Where | Defect | Status |
|---|---|---|---|
| U4, D11 | `daemon/api/orchestrator.py` | Many changes are never published on the event stream (a yield, submit, evict, eval, adapter ready) and wait for the 30 s poll | Fixed 3a76fc4 |
| U5 | `dashboard/lib/live.ts:63` | The event throttle drops the last event of a burst; a job's `done` can wait 30 s | Fixed cd85ca1 |
| U6 | `dashboard/components/live.tsx:17` | One event stream per tab over HTTP/1.1: six tabs hold every connection and freeze every page | Fixed 03abaa1 (hidden tabs; six visible windows still can) |
| U7 | `dashboard/components/jobs.tsx:159` | After Submit, the detail panel shows a different job | Fixed 89f3773 |
| U8 | `dashboard/components/jobs.tsx:649` | A hibernating or draining job cannot be cancelled from the dashboard | Fixed 89f3773 |
| U9 | `dashboard/app/runs/view/page.tsx:31` | A failed refresh reads as "not found"; `/me` then offers to forget the pairing | Fixed cbc9834 |
| U10 | `dashboard/components/invite.tsx:53` | "Copied" is shown when nothing was copied (no clipboard on plain HTTP) | Fixed 7663aca |
| U11 | `desktop/src/pages/Pool.tsx:16` | The desktop and the web count running jobs differently | Fixed b75917a |
| U12 | `dashboard/app/fleet/page.tsx:15` | A loading or unreachable pool is drawn as empty and healthy | Fixed cbc9834 |
| U26 | `dashboard/components/jobs.tsx:969` | The Desk and the Jobs page open on the newest job, not the running one: a queued job hides the training curve under "Nothing training right now" | Fixed `9307d55`, widened in `50d4c2c` (an evening Desk fell back to a sleeping served model); reproduced on the demo pool, red in `test_pages.py` |
| U27 | `dashboard/app/join/page.tsx:37`, `scripts/install.sh:188` | Every invitation's install step fetches `install.sh` from GitHub, where the repository is private, and the script downloads the binary from GitHub releases, which a closed network cannot reach; the coordinator already serves its own signed release, `install.sh` included (`/api/v1/release/`) | Open, traced; installing over plain HTTP is the owner's call |
| U28 | `dashboard/app/join/page.tsx:210` | The join page says the worker prints a pairing code; it prints one only when the desktop app asks (`pair.request`, `worker/src/main.rs:2502`), so a terminal user cannot reach `/me` | Open, traced; the owner's call: a `dscp pair` command, or `/me` taking the id `dscp identity` prints |
| U29 | `dashboard/components/jobs.tsx:607` | Every multi-group job's artefact says the groups ran the same data redundantly and that nothing all-reduces (`redundant_groups` is always filled, `daemon/scheduler/jobs.py:1869`), beside the outer sync that averages them | Fixed `8c1438a`, reproduced on the demo pool (two groups' checkpoints at step 899), red in `test_pages.py` |
| U30 | `dashboard/components/fleet.tsx:90` | The Fleet card drops the problems, version and storage `GET /workers` sends: a `disk-low` or `version-differs` machine looks healthy | Fixed `eb6ccc6`, reproduced on the demo pool (a laptop reporting `disk-low`), red in `test_pages.py`. A coordinator that knows its version refuses a mismatched machine at registration, so the card shows the version rather than judging it |
| U31 | `dashboard/components/fleet.tsx:220` | Every evening the empty pool reads as "No workers have joined" with an invitation, and the Desk paints "Dispatchable 0" red (`dashboard/app/page.tsx:73`): D23's normal empty room drawn as a broken pool | Fixed `50d4c2c`, reproduced on the demo pool (every machine detached), red in `test_pages.py`; a new pool still reads "No workers have joined" |
| U32 | `dashboard/components/jobs.tsx:926` | "Verified" is explained three ways (here, `dashboard/app/ledger/page.tsx:74`, `dashboard/app/me/page.tsx:104`), and a failed spot-check (a `rejected` credit entry the TS type does not know) is drawn green | Fixed `cd14ee0`, reproduced with a real failed spot-check on the demo pool; red in `test_credits.py` (neither balance sum counted refusals) and `test_pages.py` |
| U33 | `desktop/src/pages/Settings.tsx:50` | The app opens on *This machine*, reading "Starting" forever; Join is on page four, under a card asking for an enrolment secret the student cannot know, whose web link defaults to port 3000 | Fixed on claude/backlog-2, with S10: a machine in no pool says *No pool yet* on its first page, on Pool and in the tray, with a button to Join; the web link defaults to the coordinator's own address, which serves its pages. The enrolment secret was already only in the by-hand card. `test_desktop_pages.py` |
| U34 | `desktop/src/pages/Machine.tsx:98` | "Stops within seconds. Your work always comes first." is promised with no condition, while the fullscreen guard is blind on Wayland outside Hyprland and sway (`worker/src/guard.rs:662`) and another program's GPU load is not watched while training (`:37`) | Fixed: a worker whose fullscreen signal is blind raises `fullscreen-blind` (its remedy: pause before playing full screen), and the window says what stops it, "for full screen, battery or heat", or "on battery or when the card runs hot" where it is blind; red in `test_the_window_promises_only_what_stops_it`. Open: which desktops are blind is still suspected, and foreign GPU load while training is not watched (`worker/src/guard.rs:37`) |
| U35 | `desktop/src-tauri/src/agent.rs:274` | D15's cache cap is never set: the app passes no `DSCP_MAX_CACHE_GB` and the worker has no default (`worker/src/main.rs:673`) | Open, traced; the default is the owner's call (D15: set from measurement) |

### Install and discovery

| ID | Where | Defect | Status |
|---|---|---|---|
| S3 | `worker/src/pool.rs:741` | The cable rung finds the coordinator, but joining over a bare cable can never complete | Fixed 5fc0a6c |
| S4 | `desktop/src-tauri/src/agent.rs:158` | The desktop app cannot discover a pool; it needs a link or a typed address | Fixed b60614b |
| S5 | `worker/src/main.rs:241` | An NVIDIA driver older than 525.60 gets CPU torch silently, still advertises its card, and fails every job | Fixed: below 525.60 the card is offered as no memory and `driver-too-old` says so, with the version; and the driver is compared as `(major, minor)`, because read as a float 525.105 was below 525.60 and a newer driver got CPU torch |
| S6 | `worker/src/main.rs:640` | AMD, Intel and Apple GPUs are not detected; such machines register, idle and are never told why | Fixed: a machine with no card nvidia-smi can read is told why, from the PCI vendor of each display device: `gpu-unsupported` names AMD, Intel or Apple, and `driver-missing` an NVIDIA card with no driver; an NVIDIA card beside an integrated GPU is not told anything. Detecting and using those GPUs is v2 (Apple Silicon first) |
| S7 | `worker/src/main.rs:1309` | Windows and macOS blockers: Linux CPython, `bin/python3`, no `HOME`, `df`, Linux-only battery | Open, Sprint R |
| S8 | `worker/src/release.rs:379` | An installed desktop package cannot follow its pool's version (its binary is root-owned) | Fixed 4462d45 |

## P2

| ID | Where | Defect | Status |
|---|---|---|---|
| M6 | `daemon/node/workers.py` | Link measurements were memory-only and lost at every coordinator restart | Fixed `1aea839`, reproduced in a test |
| W11 | `worker/src/main.rs:3258` | One non-UTF-8 line of trainer output abandons a running trainer | Fixed `e9b7300`, red in its test |
| W12 | `worker/src/client.rs:2306` | `fetch_once` recurses without a limit on 416 and can overflow the stack | Fixed `e9b7300`, pinned by a test |
| W13 | `worker/src/release.rs:225` | Downloads have no size cap (`SHA256SUMS` is read whole into memory) | Fixed `baea3fb`, pinned by a test |
| W14 | `worker/src/main.rs:3692` | A refused sync upload is re-hashed and re-sent every 500 ms for 8 minutes | Fixed `e9b7300`, pinned by a test |
| W15 | `worker/src/main.rs:3157` | `adapters/` grows without bound: resume copies, unsent checkpoint copies, timed-out sync uploads and delivered stage weights are never removed | Fixed `3fabd2a`, pinned by a test |
| W15b | `worker/src/main.rs` `clear_stage_files`, `worker/src/storage.rs:67` | A cancelled job's newest `.global-N` (stage-sized) and `.rng.json` stay for good; `adapters/` is `Kept`, so `dscp storage clear` refuses it | Fixed: a stage told its job is cancelled or failed clears them as a delivered one does (e9b7ee6, the `ended` flag reached the reporter and not `clear_stage_files`); and at start the agent asks the pool (`GET /jobs/{id}`, which changes nothing) for every job it holds stage files of, and clears those of a job that is over, so a cancel that landed while the machine was off strands nothing; a job the pool does not know keeps its files. Red in `what_a_job_that_ended_while_this_machine_was_off_left_is_cleared` and a step of `test_coordinator.sh`. `adapters/` stays `Kept`: what is left in it now resumes a live job |
| T12 | `daemon/api/orchestrator.py:2640` | A resume sends every stage the whole model and its moments, and hashes the file again on every request (the `.sync-N` left by a timed-out sync: fixed in `3fabd2a`, red in its test) | Fixed: a stage the plan names is sent its own blocks, every tensor of no block and the file's metadata (where a moments file keeps Adam's step counts), cut per request into the same bytes so a Range continues it; not `for_layers_to`'s ownership rule, because a trainer takes what a resume file has of its stage and a key it lacks restarts from scratch in silence; a machine the plan does not name still gets the whole. The digest of a whole file is worked out once per version (path, size, change time). Red in `test_a_stage_resumes_from_its_own_part_of_the_checkpoint` and `test_a_resume_part_keeps_everything_a_stage_could_hold`. Resume files on the worker go at the end of its run (W15) and those of an ended job at start (W15b) |
| W16 | `worker/src/main.rs:2439` | One failed re-registration after "unregistered" ends the agent | Fixed `e9b7300`, pinned by a test |
| W17 | `worker/src/main.rs:866` | A stop request is ignored while a model fetch, verifier or eval runs | Fixed `e9b7300`, pinned by a test |
| W18 | `worker/src/main.rs:2423` | The verifier runs GPU work with no guard commit and no deadline | Fixed `e9b7300`, pinned by a test |
| W19 | `worker/src/vote.rs:229` | The election server serves one connection at a time with no overall deadline | Fixed `ad47fde`, pinned by a test |
| W20 | `worker/src/guard.rs:543` | `nvidia-smi` and compositor tools run every 2 s with no timeout | Fixed `e9b7300`, pinned by a test |
| W21 | `worker/src/main.rs:3259` | Every trainer line is echoed into `agent.log`, which is never rotated | Fixed `e9b7300`, pinned by a test |
| W22 | `worker/src/identity.rs:128` | The device key is written in place; a crash leaves a short key and the identity is lost | Fixed `dedfbcc`, pinned by a test |
| W23 | `worker/src/peer.rs:538` | The peer-sync listener spawns a thread per connection before any check | Fixed `74fc18b`, red in its test |
| W24 | `worker/src/client.rs:2521` | Re-registers when a Wi-Fi link rate changes (macOS, Windows) | Fixed `e9b7300`, pinned by a test; the macOS rate itself not seen |
| W27 | `worker/src/main.rs:4880` | A stage dropped from its job (a group that missed its syncs through an outage) trains on for nothing: its syncs and progress are refused with 409 "holds no stage" and nothing stops the trainer (round 5, `netns_pilot.py` week, pilot-a) | Fixed f01f53a: the progress reply carries it, and twice running stops the trainer as `released`; validated by the next round |
| D10 | `daemon/api/auth.py:200` | A non-ASCII bearer raises in `compare_digest`: a 500 on open routes | Fixed `39eab41`, red through the routes, the invitation and the stage proof |
| D12, U14 | `daemon/api/orchestrator.py:1676` | `GET /jobs` is unbounded, carries full curves and outputs, and is refetched about once a second per viewer | Fixed `377c0a4`, 1.23 MB to 0.01 MB for two jobs, 12 to 2 fetches in 12 s of progress, end to end |
| D12b | `daemon/api/orchestrator.py:1772` | A job's own record carries every answer, so a page watching a generation job fetches all of them at each event (1.2 MB a second for 40) | Fixed, page test first (`test_answers_are_asked_for_apart_from_the_job_that_made_them`): the dashboard asks for a job with `?outputs=false` and for `/jobs/{id}/outputs` only when `progress.output_count` changes, under a key no event makes stale. The job record still carries them for scripts (`netns_pair.py`, `cable_compare.py`) |
| D13 | `daemon/scheduler/jobs.py:1184` | Every progress POST, keepalives included, rewrites all of the job's progress rows | Fixed `8416f1d`, red counting the writes; a keepalive 15.8 ms to 0, a step 14.3 ms to 1.5 ms |
| D14 | `daemon/api/orchestrator.py:2014,2330` | Cut uploads leave `.part` files; a refused sync upload leaves its file (the sibling of `464e9ad`) | Fixed `07ab558`, red through the route and the receiver |
| D15 | `daemon/models/identity.py:235`, `daemon/node/workers.py:551` | Maps keyed by values clients choose are never pruned | Fixed `9771bfc`, red for the limiter, the link and port routes, the corpus claims and the turn order |
| D16 | `daemon/store/sqlite.py:581` | The store never rolls back, and does nothing about a corrupt file at start | Fixed `6e2ce1b`, red for the half write and the damaged file; the coordinator on a damaged file says so once and exits |
| D17 | `daemon/api/orchestrator.py:2421` | Two fetches of one sync slice can delete each other's file | Fixed `c386f8f`, reproduced with two fetches interleaved |
| D18 | `daemon/models/identity.py:187` | The challenge store is not thread-safe | Fixed `26b71d0`, reproduced with eight threads, four runs in four |
| T11 | `daemon/scheduler/dispatch.py:664` | Lease reclaim compares monotonic time with wall-clock stamps and never fires | Fixed `8d1df06`, red through a wake to fewer groups; the timeout is now of the group's silence, not the lease's age |
| T13 | `daemon/models/fetch.py:105` | No `HF_TOKEN`; gated models fail with a raw 401; the mirror token is sent to the Hub (and to its CDN on the redirect) | Fixed `6f6a0ee`, red in its test |
| T13b | `daemon/models/fetch.py:331`, `daemon/api/mirror.py:58` | Files come from `resolve/main` with no revision pinned, so two machines fetching at different times can hold different revisions; and `model-gated` reaches the console, not the agent's status | Fixed within a fetch: every file comes from the commit the listing named (`resolve/<sha>`), kept in `manifest.json` as `revision`; the mirror lists its copy's commit, serves `main` or that one and refuses another; and `model-gated` reaches the agent's status, from the Hub through `--problem-file` and from behind a mirror in its 502. Red in `test_every_file_comes_from_the_commit_the_listing_named`, `test_a_gated_model_is_written_where_the_agent_reads_it`, the mirror's gated test and `a_gated_model_reaches_the_status`. Open: two machines fetching from the Hub, not the mirror, at different times can still resolve `main` to different commits; the job does not carry one |
| T14 | `worker/trainer.py:2967` | Checkpoints counted from launch, not aligned to syncs, so a resume from the sync's weights found no moments | Fixed `c1fa3ed`, pinned by a test |
| T14b | `worker/src/main.rs:3164` | The interval is 20 steps for every job, not sized to the checkpoint and the pool's failure rate (Daly); at 1-2B that is gigabytes a stage Wi-Fi cannot drain | Open, traced |
| T15 | `worker/trainer.py:910` | `--init random` builds the whole model in host RAM on every stage; the planner has no RAM term | Fixed the build: a from-scratch stage is built on meta, its unowned layers dropped there, and its own modules made and initialised one at a time by the architecture's `_init_weights`, each from a seed of its module name on the CPU, so a layer is the same in every split (DiLoCo averages the groups from the first interval) and the run's own generator is untouched; red in `test_a_from_scratch_stage_holds_only_its_part_and_agrees_with_every_split`. Without accelerate (a CPU runtime, assigned nothing) the whole-model path stays. Open: the planner has no host-RAM term |
| T16 | `worker/trainer.py:1128` | The held-out set is the first 256 held-out ids, one slice of the corpus | Fixed `1b31001`, pinned by a test (the old selection measured: 256 from the first 4,831 of 200,000) |
| I9 | `daemon/api/openai.py:287` | A client hanging up before its first token is ignored; the request generates for nobody | Fixed `c823562`, red in its test |
| I10 | `daemon/api/openai.py:218` | Concurrent requests overrun a key's daily quota | Fixed `feb6539`, red in its test |
| I11 | `daemon/scheduler/serving.py:90` | One person can hold every row until newcomers time out | Open, traced; the owner's call: reserve a row for newcomers (a lone heavy user loses 1 of 8) or lower `max_tokens` |
| I12 | `daemon/models/generate.py:282` | The streamed text is re-decoded from the start on every token | Fixed `6db581f`, red in its test (2,003,000 ids decoded for 2,000 tokens) and compared on a real tokenizer |
| I13 | `daemon/models/generate.py:163` | Decoding forces a GPU-to-host sync in every attention layer | Fixed `6e009e0`, pinned by a test (reads counted: 8 a pass on six layers, now 0); the speed on a card not measured |
| I15 | `worker/src/main.rs:4240` | One progress POST per token can hit the machine rate limit, and tokens are then dropped | Fixed `7c0446a`, pinned by a test; the 429s themselves not reproduced (no GPU tonight) |
| U13 | `desktop/src/parts.tsx:57` | The desktop's poll timers multiply with every event that arrives during a fetch | Fixed `f3ffd79`, reproduced against the old pattern in Node (6 fetches at once, 4 loops left; now 1 and 1) |
| U15 | `desktop/src-tauri/src/main.rs:101` | Save and Leave block the window for up to 20 s | Fixed `99e2051`, red in its test (a status asked during a stop waited 19.8 s; now 0) |
| U16 | `desktop/src/pages/Machine.tsx:34` | Desktop actions fail without saying so | Fixed on claude/backlog-2: pause, resume, start, pairing, Leave and Free say what they could not do where they were pressed, Leave no longer draws a pool as left when it was not, the tray says its failures as a notification, and a file the app could not write is named. Reproduced with the DSCP folder read-only, `test_desktop_pages.py` and `agent.rs` |
| U17 | `dashboard/app/chat/page.tsx:69` | The chat's model list is never refreshed by the stream, and errors are mislabelled | Fixed on claude/backlog-2: the list's key is a string the stream marks stale on `job_state`, and a pool that does not answer says so instead of "nothing is being served". Reproduced: a model served with Chat open appeared after 22.5 s, now within a second or two (`test_pages.py`) |
| U18 | `dashboard/app/me/page.tsx:36` | Blank pages while loading, or with no `?id` | Fixed on claude/backlog-2: both pages say they are reading, and a machine's page with no id says so and links to Fleet; checked on the export's first paint and by axe (`test_pages.py`) |
| U19 | `dashboard/components/jobs.tsx:24` | Submit presets send a Hub id as `model_name`, which GOTCHAS says must be a basename | Fixed: the worker looks for `models/<basename>` before fetching a Hub id (`local_model_dir`, all three places it reads a model), and the coordinator's corpus build looks the same way instead of skipping a Hub id. The presets keep the Hub id, which is the form a machine with no copy can fetch. GOTCHAS rewritten |
| U20 | `dashboard/app/join/page.tsx:289` | The consent text says no network addresses are kept; the Fleet page shows every `host:port` | Open, confirmed in code. The registry holds each machine's dial `host`, `port` and every advertised endpoint (address, kind, interface name) in memory, not in the store, and the open `GET /workers` serves them (`daemon/api/orchestrator.py:978`); peers need them to dial. Either the text says "the address other machines dial, while it is in the pool, shown on the Fleet page", or `host` and `endpoints` go only to the operator: the owner's call on what the consent promises |
| U36 | `dashboard/app/ledger/page.tsx:41` | While loading, the ledger reads "Nothing has settled yet" with 0 FLOP (U12's class, on a page U12 missed) | Fixed `8cff62a`, with Chat's "Nothing is being served" (same class); red in `test_pages.py`, which reads each page's export |
| U37 | `dashboard/components/devices.tsx:57` | A refused device reads "Not connected, last seen ..." on `/me`, though the API says `refused` | Fixed `5ab39a2`, reproduced on the demo pool (a device enrolled and refused through the routes), red in `test_pages.py` |
| U38 | `dashboard/components/jobs.tsx:869` | A serving job's detail shows "No answers yet" forever: `serve` is not in the job JSON (`daemon/api/orchestrator.py:1509`) | Fixed `368054d`: `serve` in the job JSON, and the board, run view and job detail draw a served model as one; red in `test_openai_api.py` and `test_pages.py` |
| U39 | `dashboard/lib/orchestrator.ts:101` | A download is read whole into the tab (`r.blob()`), gigabytes for a 1-2B model, and the object URL is revoked right after the click | Fixed on the branch: the token buys a ticket for one path (`POST /tickets`, five minutes, GET only, taken by the two artefact routes alone) and the page follows a plain link the browser streams to disk; red in `test_auth.py`, reproduced on a secured demo pool in Chromium, file byte for byte |
| U40 | `desktop/src-tauri/src/agent.rs:189` | A failed join keeps only the text after `FAIL:`, dropping which addresses were tried and why each failed (`worker/src/pool.rs:764`); a hostname with no port is dialled on port 80 (`:568`) | Fixed on the branch: the error itself names every address tried and why, so the app shows what the terminal printed, and an address with no port is the coordinator's 47615; reproduced with the built binary before and after, unit tests in `pool.rs` and `agent.rs` |
| U41 | `desktop/src-tauri/src/agent.rs:109` | On Windows a crashed agent reads as alive for 75 s, spawns set no `CREATE_NO_WINDOW`, and the installer is per-machine (`desktop/src-tauri/tauri.conf.json:52`) against DISTRIBUTION's per-user layout | Open, traced; before any Windows release |
| S9 | `worker/src/netif.rs:100` | WSL is not detected; its NAT is reported as a firewall | Network fixed 1c12d72: `wsl-nat` with the Windows remedy, tested on the kernel string, not on a WSL machine. Open: the battery guard under WSL, which sees no power supply |
| S10 | `desktop/src-tauri/src/agent.rs:49` | First launch starts the agent at `127.0.0.1:8000` and provisions gigabytes before any pool | Fixed on claude/backlog-2: there is no default coordinator, and no agent is started, at launch or by Save, without a pool joined or one set by hand. Traced, then run end to end on the real app (tray only, fresh home, a stub worker): nothing started; with a coordinator set, the agent started. Unit tests in `agent.rs` and `main.rs` |
| S11 | `worker/src/probe.rs:240` | A failed probe is dropped; planning never waits for a link measurement | Half fixed: a probe that finds no path says so (`POST /workers/unreached`), and the pair is closed in that direction on every port a boundary could use, as a machine the coordinator cannot dial is, until a probe of it gets through; a port a stage measured open stays open. Red in `test_a_probe_that_found_no_path_closes_the_pair_until_one_is_measured`. Open: planning still does not wait for a pair to be measured |
| S12 | `worker/src/main.rs:1502` | pip's output is not kept, and a failure that always happens rebuilds the runtime at every restart | Fixed: pip's stderr is kept in `logs/pip.log` and its last lines name the cause (offline or a broken download, a full disk, no wheel for this machine, permission), and only the network is tried again; an agent whose build failed stays up, says `runtime-failed` with the cause and when it tries again, and waits 10 min, doubling to 6 h, instead of exiting for `Restart=always` to rebuild every 30 s; reproduced offline in a network namespace, red in `a_failed_build_says_why_and_is_kept` and `a_build_that_keeps_failing_is_tried_less_and_less_often` |
| S13 | `worker/src/main.rs:2091` | A torch version bump never re-provisions machines that already have a runtime | Fixed: at every start the agent reads the runtime's torch and transformers from their metadata and, off the pins, builds the pinned one beside it (`runtime_ready` now holds transformers too); a runtime that only lags and whose rebuild fails goes on training and says `runtime-behind`; red in `a_runtime_off_the_pins_is_rebuilt`. Open: the torch version is not sent at registration, so the coordinator cannot refuse a mixed pool |
| S14 | `worker/src/main.rs:1543` | Runtime wheels are not hash-locked; transitive versions float | Open, traced |
| S15 | `scripts/install.sh:231` | With OpenSSL older than 3 the only remedy offered is `DSCP_INSECURE=1` | Fixed a3b004b (Python's RFC 8032 verifier, not ssh-keygen: no new key copy, and RHEL 8's OpenSSH lacks `-Y`) |
| S16 | `worker/src/discovery.rs:33` | mDNS is IPv6-only, and replies can be dropped by default-deny firewalls | Fixed 1200351 (the reply still comes to the asker's ephemeral port, which a default-deny joiner drops; binding 47615 there would collide with a coordinator on that machine) |
| S17 | `daemon/models/pool.py:64` | The join link's interface skip list has drifted from Rust's | Fixed 46e1773 (red in its test: with VirtualBox, LXD, podman and Kubernetes bridges up, the LAN address fell off the six; both now read `daemon/interfaces.json`) |
| S18 | `desktop/src-tauri/windows/hooks.nsh:13` | The Windows rule lacks the UDP ports; a curl-installed coordinator opens nothing | Fixed beacade (the Windows UDP rule is unbuilt there, like the rest of hooks.nsh; a true self-test of the port needs an outside dialer) |
| S19 | `worker/src/client.rs:1414` | A machine behind NAT is told a firewall is closing its port | Fixed: the worker reads where the pool dialled (the answer's `address`), and closed everywhere at an address that is none of its own is `behind-nat`, which says a router answers for it and names Tailscale, not a firewall command; an IPv4 address written as `::ffff:` is compared as itself, and an older pool that names none is told as before. Red in `a_machine_behind_a_router_is_not_told_to_open_its_firewall`. Not run behind a real NAT |
| M4 | `daemon/node/failure.py` | The "migrating" health state can never occur (`set_migrating` has no caller) | Removed with the two tests only it kept alive: it was for QUIC connection migration (D7), and QUIC was rejected for the data plane; a short roam is a late heartbeat, which the phi detector already allows for. `by_health` no longer carries `migrating` |

## P3

| ID | Where | Defect | Status |
|---|---|---|---|
| S20 | `desktop/src-tauri/src/agent.rs:75`, `worker/src/status.rs:117` | `desktop.json` (the enrolment secret) and `status.json` are world-readable | `desktop.json` fixed 0b34320 (0600 through a new temp file; its test asserts the mode); `status.json` is the owner's call: the app reads it from an agent that may run as another user (a service), so 0600 would hide a running agent and start a second one on the same GPU, and it holds the pairing code |
| S21 | `worker/src/probe.rs:74` | The probe proof has no nonce, so one recorded hello replays forever | Fixed as planned: the listener speaks first with a 16-byte nonce, the proof is HMAC(secret, `probe:<node>:<nonce>`), `MAGIC` is `DSCPPRB2`, three rounds a connection and 2 s for the hello; red in `a_recorded_hello_is_refused_by_a_second_listener` and `a_fourth_round_closes_the_connection` |
| S23 | `worker/src/release.rs:362` | The signed list names no version, so any older signed release is a valid align target; the release smoke test cannot fail | Fixed ac463d9 (by the version the signed binary says, not a new signed manifest: published releases stay installable. Within one version number a rollback is still possible, and an align to an older version the pool names is still followed, as the coordinator is trusted for which version) |
| S22 | `scripts/install.sh:292` | The installed binary is never run; `mv` across filesystems; "latest" from the rate-limited API | Fixed ce9407d (`upgrade` in release.rs still asks the API for latest) |
| S24 | `worker/src/client.rs:721` | `pool_ip` splits an IPv6 URL at the first colon | Fixed 053fe42 (red in its test: `None` for `http://[::1]:8000`; `local_address_towards` also bound an IPv4 socket only) |
| D19 | `daemon/api/orchestrator.py:3615` | Reads and writes that reach past the shared lock | Fixed `f85f347`, the `_publish_state` race red in its test |
| D20 | `daemon/api/orchestrator.py:2683` | Arithmetic verification has no producer: nothing passes `--commit-every` | Open, half fixed: a claim is challenged only against the weights it ran on (fb18bfb). The producer was built (aaec8ea) and reverted (8fc15d8) after `netns_chaos.py --scenario 9` on three machines: the verifier is not passed `--stage-idx`, and a leased claim (D25) names no span, so a verifier rebuilds other windows and fails honest work. The same run's other two findings are fixed: a verifier is stage 0 of 1 and needs no `--stage-idx` (be55730), and a check a machine could not complete waits 5 minutes, doubling to an hour, instead of being fetched and loaded again on every poll (cf98e4a). A claim now names the windows it trained on, the pool serves those by id and the verifier reads exactly those (694943a). On `claude/d20` (the producer again, 3817306) scenario 9 found one more: a bfloat16 stage upcasts its activation and labels the claim float32, so it was judged at float32's 1e-3 and every honest claim failed (28 to 32 of 32 values); the honest gap on SmolLM2-360M's first 17 layers is 1.9% at most. 40f84ae names the dtype the stage computed in, and scenario 9 passed 5 of 5 on it (every check agrees). Waits for the owner: it reverses D14's "commitments are made at float32 even in a bfloat16 run", so a bfloat16 claim is judged at bfloat16's 15% bound (the verifier still recomputes at float32). On a yes: D14's sentence rewritten, `claude/d20` merged, the row Fixed |
| D21 | `daemon/api/orchestrator.py:4610` | Prometheus labels are not escaped; `num_hidden_layers` has no upper bound | Fixed `374b7cf`, red in its tests |
| D22 | `daemon/api/orchestrator.py:3471` | A hung corpus build blocks that corpus forever | Fixed `fd20ccd`, both hangs red in its test |
| D23 | `daemon/api/events.py:197` | `request.is_disconnected()` never says yes behind the app's HTTP middleware (it reads inside a task group, in a scope already cancelled); the event stream ends at its next keepalive write instead, so nothing is lost but the check is dead | Fixed b4abd36: the dead check removed; the stream ends at the next keepalive write after the client leaves, as measured under uvicorn (found with I9) |
| D24 | `daemon/scheduler/dispatch.py:911` | An empty room while an outer step is open is read as a machine that died, and the job is rejected | Fixed 31cbb3b, red in its test with the pool's own message. Found on the pilot: the week's job `15955223842d` rejected 2026-11-03 22:00 NPT at step 4479 (resume point 4460); node-a's goodbye was lost to a failing link, node-c's arrived. The operator's way back for a job already rejected so: `POST /api/v1/jobs/{id}/revive` (`0b07381`). Both shipped to the pool as hotfix 0.12.9 (`hotfix/0.12.9`) on the owner's word |
| D25 | `daemon/scheduler/jobs.py:962`, `:1565` | A second job is planned onto the machines a first one holds, and one of them never starts | Fixed, red through the API first (`tests/integration/test_two_jobs.py`): a machine is in one job at a time. `plan()`, the dry run and group placement leave out what other planned, running or draining jobs hold; a job that fits only with those machines waits ADMITTED (`job-waits-for-machines`) and is placed on the tick they come free; a recovery or re-plan that would need them hibernates on its checkpoint. Admission sizes Tier 1 as it will be once those jobs are done (`_as_if_free`): against the free memory a busy machine reports, a second job was refused outright |
| D25b | `daemon/scheduler/jobs.py:985` | A machine running a finished job's benchmarks was left out of the next plan, not waited for, so a job that needed it was refused (`netns_pair.py --scenario pipeline`, twice) | Fixed 94084d6: an evaluator is held by the job it evaluates; red in `test_a_job_waits_for_a_machine_evaluating_a_finished_one` |
| T17 | `worker/trainer.py:2800` | The in-interval position uses the relative step | Fixed `1b5a192` (with T6: the position is taken from the absolute step) |
| T18 | `daemon/scheduler/jobs.py:2333` | Resume steps mean two things, and curves keep pre-rollback values | Curves fixed: a group handed a resume point forgets its training and held-out curves from there (`LossSeries.rewind`), and the store deletes those rows, since it only ever appended past what it wrote; a `done` event's losses land on their own steps (`first_step`), not from 0. Red in `test_the_curve_shows_what_a_rollback_trained_not_the_spike_it_undid` and `test_a_rewound_curve_is_stored_as_it_reads`. Open: a shard checkpoint's step is the last step done and a sync's the next to run, so a shard resume trains one step again |
| T19 | `worker/trainer.py:2645` | The spike detector's warmup restarts at every launch | Fixed: a checkpoint writes the detector's baseline into its `.rng.json` with the step, and a resume on the same machine at or after that step takes it back; a rewind or a rollback (`--skip-steps`) resumes before it and starts fresh, as `reset` does. Red in `test_the_spike_detector_resumes_where_its_checkpoint_left_it`. A resume on another machine still starts fresh, as its generators do |
| I16 | `daemon/scheduler/serving.py:145` | Requests on a re-planned stage wait out their timeout | Fixed 713d39c (red in its test: an answer in progress when its model went to sleep waited out the token timeout; re-placement and failure were already handled by I3's `f884df6`) |
| I17 | `daemon/api/openai.py:129` | `/v1/models` lists placements that cannot answer yet | Fixed with a `status` per model (`ready`, `loading`, `asleep`, `waiting`), ready once the first stage asks for a request since its placement and not after a re-placement or a sleep; Chat says it beside the name. Red in `test_a_listed_model_says_whether_it_can_answer_yet` and `test_a_model_that_cannot_answer_yet_says_so_where_it_is_chosen`. Requests to one not ready still wait (I3). Was: Open, traced. Readiness is knowable: a first stage asks `GET /jobs/{id}/requests` only once its trainer is idle, so "asked since this placement" (cleared by `Serving.replaced`) is ready. A `status` per model in `/v1/models` is safe; answering 503 at once while not ready is a choice against I3, which keeps queued requests waiting through a re-placement for the new first stage |
| I18 | `daemon/models/generate.py:49` | Sliding-window models are refused only after every stage has loaded | Fixed as traced: the trainer runs the same check on `AutoConfig` (`check_config`) before it loads a weight. Red in `test_a_sliding_window_model_is_refused_before_a_weight_is_loaded`. The machines are still placed and the model fetched; a submit check needs the defaults per architecture. Was: Open, traced. A submit check cannot read the raw `config.json` as `check_generatable` reads the built config: transformers 5.8.1 fills class defaults the file may omit (Mistral `sliding_window` 4096; Qwen2 and Qwen3 `use_sliding_window` False, with `layer_types` from `max_window_layers`; Gemma3 a pattern of 6), so it needs those defaults per architecture or a config built with transformers. Exact and cheaper: the trainer runs the same check on `AutoConfig` before it loads any weight |
| I19 | `dashboard/app/chat/page.tsx:146` | The length-limit note is overwritten; failed turns poison the conversation | Fixed: the note is kept beside the count ("7 tokens in 1.2 s, stopped at the length limit"), and a question whose answer failed or never came is left out of what is sent, with its answer; both stay on the page. Red in `test_a_failed_turn_is_not_sent_again_and_a_cut_answer_says_so` |
| I20 | `daemon/coordinator.py:395` | Validation errors on `/v1` are not in OpenAI's error shape | Fixed 756e252 (red in its test: 422 `detail` for `max_tokens: 16384`; now 400 `invalid_request_error` naming the param, in the shipped app) |
| U21 | `dashboard/components/jobs.tsx:180` | Accessibility: unlabelled inputs, no `aria-current`, chart with no text alternative | Fixed on claude/backlog-2: the labels were fixed by F26; the rail and the selected job say `aria-current`, the loss chart has a name and the curve in words, the arrow keys move its tooltip, and the tooltip names each line. `test_pages.py`, axe on every page |
| U22 | `dashboard/components/runs.tsx:274` | Step counts and loss precision differ between views | Fixed on claude/backlog-2: every view counts a run from its slowest stage and steps from 1 (the chart, a machine's own step and the app's "19 of 20" counted from 0), a loss is shown to three places everywhere (`lossText`), and time left includes each stage's measured wait at the outer-sync barriers. `test_pages.py` |
| U23 | `desktop/src/parts.tsx:13` | The desktop re-declares the dashboard's refresh rules and copy; no frontend tests | Fixed: refresh rules 06a03f3, imported from `dashboard/lib/refresh.ts`; copy, run states and tiers from `dashboard/lib/words.ts` (F23); the pages are read in a browser by `tests/integration/test_desktop_pages.py` (16 tests, the Join flow 4fe20cb) |
| U24 | `dashboard/components/runs.tsx:379` | The runs board fades in without bound and is never paged | Fixed on claude/backlog-2: the fade went with the console redesign (13d55ee); the board shows every open run and the six that ended last, newest first, with a button for six more. `test_pages.py` |
| U25 | `dashboard/components/fleet.tsx:218` | Stale commands and unexplained units in the copy | Fixed on the branch: `dscp coordinator` for the remedy, "suspicion" with what moves it for phi, "moved at the last sync, per weight (RMS)" for drift, the rail's interval for its tick count, Balanced for "yes", credits on the ledger's columns, the system's theme when none is chosen, groups in number order; the Desk's loss card was U26. Red in `test_pages.py`; the theme checked in Chromium both ways |
| U42 | `dashboard/components/fleet.tsx:208` | "All links measured" sits above cards that each say "to the coordinator: not measured yet" (`:149`): the chip counts links between machines only | Fixed `16044eb`, and the chip is gone with fewer than two machines; red in `test_pages.py` |
| U43 | `daemon/api/orchestrator.py:1250` | Attendance was attended time over the whole week's window whatever the pool's age, so a new pool read as attended 0.0 h/day and a run page said "Days, at 0.0 h/day measured: 188.4" | Fixed on the branch: a share of the time watched since the first session, with `observed_h` beside it, and the board and run page call it measured only after a day of it; red in `test_orchestrator_api.py` and `test_pages.py` |
| U44 | `dashboard/app/globals.css:75` | The eight machine colours fail colour-blind separation in both themes (worst adjacent pair OKLab ΔE 2.1 dark, `#f2637e` and `#3fbf7f`; 4.0 light; floor 6, target 8), the dark steps sit outside the lightness band, and five of the eight are the status colours' exact hexes (signal, hot, good, warn, crit), so a laptop is marked in the error red | Fixed on claude/backlog-2: the owner chose (a). The same eight families re-stepped per theme, each at least OKLab dE 10 from every status token, inside the chart band at 3:1 on both card surfaces, ordered so neighbours stay apart (worst neighbouring pair dE 14.2 colour-blind and 16.9 normal in dark, 12.1 and 16.7 in light; the dataviz validator passes every check in both themes). Any two machines can still meet, and the closest pairs are below the floor; a machine's name is always beside its colour |
| M1 | `daemon/api/server.py`, `daemon/coordinator.py` | Two apps: most Python tests build the legacy one, so the shipped app's wiring is barely tested (how M9 hid) | Fixed 9b5b433 (the tests; the legacy app itself stays for daemon/main.py and its own tests) |
| W25, D23, M7 | `worker/src/main.rs`, `worker/src/client.rs`, `daemon/api/orchestrator.py`, `daemon/scheduler/jobs.py` | Modules of 3,000 to 5,000 lines with repeated helpers; split by service | Open |
| M8 | `dashboard/lib/orchestrator.ts` | Unused types and exports used only in their own file | Fixed e7accd7 |

## Dead code to remove

Checked for callers in `daemon/`, `worker/`, `dashboard/`, `desktop/`, `scripts/` and `tests/`.
Remove each with the test that only it kept alive, or wire it if a row above says it should work.

- `daemon/models/mirror.py` `is_warming`; `daemon/pipeline/schedule.py` `activation_bytes_in_flight`; `daemon/store/sqlite.py` `leave_session_job`, `clear_sync`.
- `daemon/models/identity.py` `RateLimit.sweep` (should be called, D15); `daemon/api/orchestrator.py` `_read_capped`; `WorkerRegistry.drop(said_goodbye=False)`, which no caller passes.
- Test-only: `daemon/data/schedule.py` `exhausted`, `advance_epoch`; `daemon/node/failure.py` `interval_stats`; `peer_tracker.py` `sorted_peers`; `daemon/models/pool.py` `is_invite_code`; `JobQueue._schedules` and the `_skip_windows` bookkeeping; `Window.scored` (should filter, T7).
- `POST /jobs/{id}/commitments`, `record_commitment`, and the trainer's `commit_activation` (D20: wire or remove).
- `dscp run` in the worker (`main.rs` `send_frame`, `recv_frame`, `Trainer`, `run`, `IPC_PORT`): it cannot work, and blocks forever on `accept`.
- `client.rs` `Assignment.assigned`, `Assignment.kind`, `EvalAssignment.adapter_url`; `HostFacts.runtime`, never set (S5).
- The inference-era app: `daemon/api/server.py`, `daemon/scheduler/dispatcher.py`, `daemon/main.py` and their Docker service (D9, M1, M2). Needs the owner's word, since COMMANDS.md documents it.

## Decisions worth revisiting

Each needs the owner's word before it changes, because it is a decision rather than a defect.

- **One lock for everything** holds only while every guarded method costs the same whatever the model size; D1, D3, D7 and D13 break that. A test that fails when a guarded method reads shard bytes would hold the line.
- **Starting fresh when a checkpoint fetch fails** reports random or base weights as step N and averages them into the pool. Refusing and retrying is safer.
- **A sync that times out lets a group train on alone without saying so**; over the relay that switches DiLoCo off.
- **`SPIKE_SKIP_STEPS=200` against 20-step leases**, and five rollbacks per group for the job's life.
- **`DEFAULT_SYNC_EVERY=20` against D17's "about 500"** for pre-training, where a sync is a whole model.
- **Plain HTTP for a pool named by hand** carries tokens and assignments in the clear; with W1 and W13 that is real damage.
- **Rollback through align** (S23): refuse to move below the current version unless the pool signs for it.
- **`adapters/` marked kept**, so `dscp storage clear` cannot free it.
- **Guards sampling `nvidia-smi` every 2 s everywhere**, idle laptops included.
- **Replica snapshots every 10 s while training**, downloaded at each heartbeat.
- **Shards of terminal jobs kept forever**, failed and cancelled ones included.
- **Authentication off unless configured** while the coordinator binds `0.0.0.0`.

## What is missing, not broken

The reports list these in full; the headings are here so they are planned rather than forgotten.

- **Training** (T report, "Missing compared with a SOTA trainer"): per-job hyperparameters, fp32 master weights, a global non-finite and gradient-norm check across stages, token-weighted loss, an eval of the merged pre-train artefact, OOM handling, sample-exact resume, sized checkpoints, fp16 for pre-Ampere cards, an MoE balancing loss.
- **Inference** (I report, sections 1 and 3): `/v1/completions` (on `claude/tools`, without `suffix`, `logprobs` or `best_of`), full sampling, prompt caching and chunked prefill, `logprobs` and `n`, JSON mode and grammars, tools (`tool_choice` auto and none, through the model's own template, on `claude/tools`; `required` and a named function need constrained decoding), serving metrics, a chat UI with markdown, parameters and history, the same chat in the desktop app.
- **Training visuals** (U report, ranked): throughput and step time over time, where a step's time goes, each machine's share, the outer-sync timeline, spikes and rollbacks on the loss curve, data progress, held-out loss on the desktop, the LR schedule, peak memory per stage, who was attached when.
- **Platforms** (S report, the OS by step table): Windows and macOS workers and installers, AMD and Apple detection, the Tauri updater, discovery in the desktop app.

## Suggested order

1. The open P0s, crashes first: U2, I1, U1, then D2 and D1, then the training-correctness P0s (T1, T2, T4, T5, T3).
2. The shared-lock class together, since one test guards them all: D3/T10, D7, D6, D13.
3. Security P1s: W2, D4, D9.
4. Whatever blocks a real person's first hour on their own machine: S5, S6, S10, W6, U9, U12, then U27, U28, U33.
   The UI rows from U26 on come from the UX review of 2026-11-04 (`docs/research/UX_2026-11-04.md`), whose plan orders them: the false screens first (U26, U29 to U32).
5. Then the rest of P1 by area, then P2.
