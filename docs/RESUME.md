# Where we stopped: 2026-12-24 (paused for a few days)

Read [`DECISIONS.md`](DECISIONS.md) for what is settled and why.
Read [`research/OWNER_DECISIONS_2026-12.md`](research/OWNER_DECISIONS_2026-12.md) for what the backlog waits on, each with a recommendation.
Read [`reference/GOTCHAS.md`](reference/GOTCHAS.md) before touching the pool.
What each earlier session did, dated, is in [`reference/SESSION_LOG.md`](reference/SESSION_LOG.md).

## Paused 2026-12-24: read this first

The owner paused the project for a few days and asked for a deep clean of every machine and drive first.
Everything below was true on 2026-12-24; the cleanup itself is recorded in the next section.

**Critical, before anything else is wiped:**
- **The release-signing key** is `~/.dscp-signing/release.key` on node-a and nowhere else (fingerprint `2e747fb6476a8047`). Losing it means every installed machine needs a hand reinstall under a new key. Back it up offline (a password manager or an encrypted USB stick) before any reinstall of node-a; nothing in the cleanup touches it.
- **Every git ref is on GitHub.** `hotfix/0.12.9`, `v0.12.8` and `v0.12.9` were the last local-only refs and were pushed on 2026-12-24.
- **Unpublished signed releases** live only in `$DATA/dscp/releases` (`v0.12.8`, `v0.12.9`, `v0.12.11`); kept.
- **The pilot pool's upgrade to 0.12.14 was approved on 2026-12-10 and not done.** node-c's coordinator and agent and node-a's agent still run 0.12.13; every unit is stopped. Do it first when work resumes (item 7 below).
- **Model weights are gone from node-a and node-c.** `$DATA/dscp/models` was emptied on 2026-12-11 and node-c's model weights went too, by someone other than Claude; on 2026-12-18 `TOSHIBA_EXT/gpu-vm-archive` kept their configs, tokenisers and weight checksums (`dscp-models-sha256.txt`; its rsync stopped with code 20). Before any training, fetch the weights again from the Hub: `HuggingFaceTB/SmolLM2-135M`, `-360M`, `-1.7B`, `Qwen/Qwen3-4B`, `01-ai/Yi-1.5-6B-Chat`, and check them against that file. `TOSHIBA_EXT/dscp/models` still holds SmolLM2 (135M, 360M, 1.7B) and Qwen3-4B from September, the only local copy: copy those from there instead of downloading them.
- **`ssh nworks-second` times out** on its configured public address (port 6363); Tailscale reaches node-c: `ssh -o HostName=100.110.244.74 -o Port=22 nworks-second`.
- **node-c's disk** was at 95% (5.2 GB free on 2026-12-24, 9.9 GB on 2026-12-10), the growth other projects' (`clipnepal`, `fyp-street-change`, `birat-studio-worker`); after this clean it has 14 GB free.
- **`.pulse/`** (the Pulse dashboard's state) was found deleted in the working tree, not by Claude; restored from git on 2026-12-24.
- **node-c's standing stack from September** (`~/.dscp`, with `dscp-orchestrator.service`, `dscp-worker.service` and the `dscp-backup` and `dscp-snapshot` timers): on the owner's word (2026-12-24) its training runtime and uv cache went (9.8 GB to 2.1 GB); its database, backups, corpus, identity, repository and units are kept and untouched. The timers are still active, taking an hourly snapshot of a stopped orchestrator; they are the owner's to disable.

## The deep clean of 2026-12-24, and how to rebuild

Every item removed rebuilds by itself or from a documented command; nothing removed is a result, a key, an identity, a database or a release that exists nowhere else.

| Where | Removed | Rebuilt by |
|---|---|---|
| New Volume `dscp/runtime/py312` (6.9 GB) | the training runtime node-a's pilot agent uses (`~/.local/share/dscp-office/runtime` links to `dscp/runtime`, which is kept, empty) | the agent's first start, or `DSCP_HOME=~/.local/share/dscp-office ~/dscp-office-bin/dscp-worker provision` (downloads PyTorch, several GB, minutes) |
| New Volume `dscp/rust` (2.7 GB) | the cross-compile kit for Windows and macOS checks | CI does those checks; to check locally again, `reference/DEPLOYMENT.md` *Building for Windows and macOS* |
| New Volume `o1-b` (680 MB) | O1's second worker home (O1 is answered, `research/o1-results.json`) | "How to pick up O1" below |
| New Volume `dscp/tmp/pilot-coordinator`, `dscp/cargo-home`, `dscp/cache`, `dscp/pip-cache`, `dscp/npm-cache` | `netns_pilot.py`'s coordinator venv, download caches, the integration tests' offline caches | the first run of each |
| New Volume `dscp/releases/v0.12.12`, `v0.12.13` | copies of published releases | `gh release download v0.12.1x --repo ToniBirat7/dscp` |
| The repository | `.venv`, `dashboard/node_modules`, `desktop/node_modules`, `dashboard/out`, `desktop/dist`, lint and type caches | `uv sync --extra dev`, `npm ci` in `dashboard/` and `desktop/`, `DSCP_EXPORT=1 npx next build` |
| node-a home | `~/.local/share/dscp-office/coordinator/venv`, `~/.cargo/registry` | the coordinator's first start ("building the coordinator's runtime"); the first `cargo build` |
| node-c `~/.dscp/runtime/py312` (7.5 GB), `~/.dscp/uv-cache` | the training runtime shared by `~/.dscp`, `~/.dscp-office` and `~/.dscp-g6` (their `runtime` links to `~/.dscp/runtime`, kept, empty) | the first agent start, or `provision` with that agent's `DSCP_HOME` |
| node-c | the coordinator venvs of `.dscp-office-pool`, `.dscp-office` and `.dscp-g6`, `.dscp-g6/pip-cache`, `dscp-office-bin/release-0.12.11` (logged in `~/.dscp-office-pool/interventions.log`) | the pilot coordinator's first start, a few tens of MB |
| Toshiba `dscp/` | the September runtime (12 GB), its uv cache, old binary, repository copy and logs; `dscp-e2e-n8` (a November end-to-end run); `hf-cache` (a test model), `datasets` (copies of New Volume's, and a token cache), and the adapters of the August and September spikes no document names | nothing needs them; a corpus's token cache rebuilds from its JSONL |
| Docker on node-a | `dscp-test` | the first `test.sh` (`--torch` builds `dscp-test-torch`, about 4 GB on `/`) |

Kept: `dscp/datasets` (the 127M-token FineWeb-Edu corpus), `dscp/releases/v0.12.8`, `v0.12.9`, `v0.12.11` (unpublished) and `v0.12.14` (the approved upgrade's source), `dscp/bin` and `dscp/repo` (node-a's September unit), every pilot home's identity, secrets, database, shards and release mirror, and on the Toshiba drive `dscp/models`, the adapters of jobs `80517fa859eb` and `61dccaecc08d` (the acceptance runs in `DECISIONS.md`) and `gpu-vm-archive`.
Not this project's and left alone: Docker's images, volumes and build cache (JobPilot and others), `$DATA/uv-cache` (16 GB, about 4.4 GB not shared with any venv), `$DATA/.pnpm-store`, `TOSHIBA_EXT/restic-laptop` (the owner's daily laptop backup, `restic-backup.timer`), `~/.cache/ms-playwright` (the page tests use it, with other tools), node-c's `bench`, `clipnepal`, `fyp-street-change`, `birat-studio-worker`, `nepali-v6` and `~/bin`.

**Order to resume:** `uv sync --extra dev` and `npm ci` (dashboard, desktop); `./scripts/ops/verify.sh --fast`; the pilot upgrade to 0.12.14 (the coordinator rebuilds its venv on start); fetch model weights before any training run.

## Hardware now (2026-12-08)

Available: node-a (this machine, RTX 3060 Laptop, 6 GB) and node-c (`gpu-vm` over Tailscale, RTX 5070, 12 GB; the pilot's units run there and are touched only on the owner's word).
Not available: node-b (the Windows laptop, GTX 1650 Ti) and the owner's Mac.
The external Toshiba drive is attached again (2026-12-24) and holds DSCP files: `TOSHIBA_EXT/dscp` (the home used until 2026-09-07, now its models and two adapters) and `TOSHIBA_EXT/gpu-vm-archive` (see above).
GitHub's Windows and macOS CI runners are not those machines and stay in use.

## Who works on what

Three agents shared the work through `.convo/` (git-ignored, one file each): Claude operates the pool, fixes the backlog, merges and releases; Antigravity built the chaos and eval tooling and the first-user walkthrough; Codex took scoped feature slices (last on 2026-11-01).
Claude's last session was 2026-11-18; Antigravity reconstructed the state and cleaned the workspace on 2026-12-08.

## The repository (2026-12-09)

- `master` is the only line of development and is pushed.
- Kept on purpose: `claude/d20` (D20's producer, merged on the owner's yes), `claude/sync-uplink-2` (A8, measured and not merged: `research/RESEARCH_REGISTER.md`, `spikes/PILOT_DRY_RUN_RESULTS.md`), `hotfix/0.12.8` and `hotfix/0.12.9` (the pilot's release lines, tagged `v0.12.8` and `v0.12.9`; all on GitHub since 2026-12-24), and the ten `research/*` branches (the only copy of the research corpus).
- The 25 merged branches were deleted on GitHub on 2026-12-09, each checked first: 21 were ancestors of master, and four (`claude/n6-lost-group`, `-2`, `ag/evals`, `ag/first-user`) held only patches master has; `claude/sync-uplink` and `-3` held `claude/sync-uplink-2`'s one patch, which stays.
- Worktrees live beside the repository as `$DATA/wt-<name>` (on New Volume, never under node-a's root) and are removed once merged; build trees in `$DATA/dscp/` are rebuilt by the first `cargo build` or `test.sh` (a few minutes).

## The plan, in order (replanned 2026-12-09)

Antigravity audited the overnight work on 2026-12-09 (46 commits, `084096da..2610eaaa`).
Each of its findings was checked in the code before it went in a row: two held and are fixed (D100's cold start, D121), and its research list is O16, O3 and D41, already in [`research/RESEARCH_REGISTER.md`](research/RESEARCH_REGISTER.md), with O16 brought up to date.
Its recommendations on the owner's calls are recorded below as its view, not as decisions.

### Done since 2026-12-08

- **D43 is built** (approved 2026-12-08): D101/D103 dial order (all 12 `netns_pair.py --scenario pipeline` checks pass), D114 (`netns_chaos.py --scenario 13` 4 of 4; it found the rule too narrow, fixed in `787ad183`), D119 retention (`netns_pair.py --scenario linger --reps 8` 5 of 5 after three races it found were fixed), D100/D111 speed-aware split (unit-tested; a live two-machine run is on the owner's word).
- **D100's cold start** (`ec0eaabf`): a stage still training leaves its speed after three settled steps, so the first run of a model teaches the next plan even when cancelled. Serving still learns no speed.
- **D121** (`6ce9be62`): the dashboard export is reproducible, so the desktop package carries the signed worker, and `release.sh` refuses one that does not.
- **0.12.12 is public** (published 2026-12-09 on the owner's general go-ahead): tag `v0.12.12` at `9b844d37`, eleven assets, the downloaded copies verify, archived in `dscp/releases/v0.12.12`. Its .deb has D121's mismatch: a desktop agent that takes its pool over serves no release mirror until 0.12.13.

### Next, no decision needed

1. **W25, D23, M7: split the 3,000 to 7,000-line modules by service**, with the suites as the safety net.
   `daemon/api/orchestrator.py` is done (merged 2026-12-08): 5,492 to 2,736 lines, ten modules (`corpus`, `datasets`, `artefact`, `sync`, `replica`, `handover`, `devices`, `release`, and `transfer` with no routes).
   Pattern: a module with its own `router`, included beside the orchestrator's in `daemon/coordinator.py` and `daemon/api/server.py` and walked in `tests/integration/test_route_owners.py`; it imports `orchestrator as orch` and reads the coordinator's state as `orch.<name>` at call time (`reset_state` rebinds it); its own state is forgotten by a `reset()` that `reset_state` calls.
   Traps that each cost a red run: a test that reaches a moved name, or a name the moved code imports, in any of five forms (`orch.X = ...`, `setattr(orch, "X")`, `setattr("daemon.api.orchestrator.X")`, `patch("daemon.api.orchestrator.X")`, `from daemon.api.orchestrator import X`), and a Rust test that reads a Python constant by path (`worker/src/client.rs`); a reset kept where it was, in `reset_state` or in `configure_pool`; a name bound locally in the moved code is not the module's.
   `daemon/scheduler/jobs.py`: 6,995 to 3,533 lines. Its module-level tail is `assignments.py` (what a worker runs) and `outer.py` (outer sync's lock-free work). `JobQueue` (2026-12-09) is split as functions of the queue (not mixins, which mypy refuses across sections, nor a `Protocol` of the shared state, a hundred lines of stubs; this keeps the lock and `_persist` in one class): `checkpoints`, `sync_rounds`, `spotchecks`, `rollback`, `job_data`, `regroup` and `job_evals`, each `def name(q: JobQueue, ...)` with its body unchanged but for `self`. A method reached from outside the module keeps a one-line method on the queue, with its `@guarded` and its signature, so the lock and every caller are as before; one called only inside the module is called directly, except that an unguarded caller reaches a guarded one through the queue's method. `jobs.py` imports the modules at its end, since they import its names. The move was a script over the AST, not hand edits. Left in the class: planning and admission, progress, settling and credit, rates, about 3,000 lines.
   Trap: a test that patches a `jobs` constant the moved code reads must patch the module that now reads it (`SYNC_DEADLINE_S` is `sync_rounds`').
   `daemon/api/server.py`: 3,280 to 1,613 lines, its 38 stats and history routes out as `inference_stats.py` and `shard_stats.py`; the rest are closures over `create_app`'s settings and peers.
   `worker/src/client.rs`: 4,710 to 3,730 lines (`host.rs`, `assignment.rs`). `worker/src/main.rs`: 7,284 to 2,472 (`provision.rs`, `doctor.rs`, then on 2026-12-09 `agent.rs`, `launch.rs`, `carry.rs` and `supervise.rs`), each reading the crate root through `use crate::*` and taken back the same way; a struct's fields read outside it need `pub(crate)`.
   `worker/src/client.rs`: 3,730 to 1,711 on 2026-12-09, its transfers, standby state and corpus tests in child modules (`client/transfer.rs`, `client/standby.rs`, `client/corpus_tests.rs`), which see `Client`'s private fields without any change to them.
   Left, optionally: `worker/trainer.py` (about 4,600 lines: training, generation and evaluation). Not split on 2026-12-10 for what it touches beyond the file: `worker/build.rs` packs `worker/trainer.py` by name and `worker/src/embedded.rs` tests for it, the deploy step copies that one file (a `main.rs` test reads the `cp` line), `scripts/ops/pool.sh` sets `DSCP_TRAINER` to it, and `scripts/ops/sync_node_b.sh` copies it. A split carries sibling modules through all five, and runs `netns_pilot.py` after.
2. **Dead code**: the clear cases removed 2026-12-09 (`dscp run`, three unread assignment fields, three helpers); what is left in BACKLOG's list is test-only code that a row says to wire, or waits on the owner.
3. **0.12.13 is public** (2026-12-09): tag `v0.12.13` at `d75b357e`, Windows and macOS CI 48309678376 and release-build 48309686735 green, `netns_pilot.py` 13 of 13 on the split code, `verify.sh --fast` 16 of 16; eleven files archived in `dscp/releases/v0.12.13`; the .deb's worker is the signed one (D121), and the public `install.sh` installs it. Notes in `.convo/release-0.12.13-notes.md`. The pilot pool runs it since 2026-12-10 (the owner's word): node-c's coordinator and agent and node-a's agent, each by plain `upgrade` from a `file://` copy of the release.
4. **O16 is answered** (2026-12-10, [`research/RELAYED_MACHINE.md`](research/RELAYED_MACHINE.md) section 3.3): simulated SparseLoCo costs +0.182 held-out at 3.12%; its best setting here, 25% with no error decay, +0.025 at 500 steps and +0.031 at 2,000, at 2.4 times fewer bytes than int8. int8 stays; placement (3.2) handles a relayed machine.
5. **D100 and D111 checked live** (2026-12-10, the owner's word), on the pilot pool with node-a made Tier 1 for the run (the pilot admits only a job Tier 1 alone can hold, and node-c was its only anchor), over Tailscale's relay.
   Yi-1.5-6B-Chat, LoRA at nf4, 2048 tokens by 2: planned by memory, node-c layers 0 to 19 and node-a 19 to 32 (`94e85a73a45a`); each stage left its speed after three settled steps, running (node-c 0.098 s a layer a step, node-a 0.263), and the job was cancelled at step 22.
   The same job previewed again: node-c alone, node-a left out, "about 19.2 steps a minute against 12.8" (D111). At 4096 by 2, which node-c cannot hold alone, the split moved from 19 and 13 layers to 24 and 8 (D100), and that plan trained (`212664de531f`).
   The first attempt, at int8, found an int8 stage loading the whole model (INCIDENTS, 2026-12-10), fixed in `c4db4e1f` and released in 0.12.14 (item 7).
   After: node-a back to Tier 2, every pilot unit stopped. node-a's agent was killed at stop: omarchy gives every user unit 2 s (`/etc/systemd/user.conf.d/10-faster-shutdown.conf`), so node-a's `dscp-pilot-worker.service` now sets `TimeoutStopSec=30` (still disabled).
6. **O3 measured in simulation** (2026-12-10, [`research/RESEARCH_REGISTER.md`](research/RESEARCH_REGISTER.md) O3): the pool's late merge, run exactly, on four small groups with one late by 1 to 16 outer steps. The damping `w(k)` is the safe weight (weight 1 is the only arm that measurably hurt), the bound of 4 refuses merges that still helped by under 0.001 and stays for the disk it saves, and no arm moves a run's end by more than 0.0003. No code change. Next, if pursued: one delayed group on O1's 135M FineWeb-Edu harness.
7. **0.12.14 is public** (2026-12-10): tag `v0.12.14` at `ff9d80fa`, carrying the int8 fix; Windows and macOS CI 48592780293 and release-build 48592787355 green, `verify.sh --fast` 16 of 16, `netns_pilot.py` 13 of 13 on the signed worker; eleven files archived in `dscp/releases/v0.12.14`, the downloaded copies verify, and the public `install.sh` installs 0.12.14. Notes in `.convo/release-0.12.14-notes.md`.
   The pilot pool still runs 0.12.13. The owner approved its upgrade to 0.12.14 on 2026-12-10, to be done on 2026-12-11: node-c's coordinator and agent and node-a's agent, by item 3's recipe, units stopped after as found.

### Waiting on the owner

| Item | What is asked | Antigravity's view (2026-12-09) |
|---|---|---|
| D20, D81, D82 | bfloat16 spot checks at bfloat16's bound, dtype from the coordinator, the coordinator sets the commit cadence ([`OWNER_DECISIONS_2026-12.md`](research/OWNER_DECISIONS_2026-12.md) section 6) | Approve as recommended |
| Section 7 | I11, U20, U27, U28, U35, D62, S20, U52 | Approve all eight as recommended |
| The pilot's acceptance run | A clean multi-day run on node-a and node-c ([`design/PILOT.md`](design/PILOT.md)); the dry run of 2026-11-01 failed three rows, each traced to a cause fixed since | Run it, shortened to one or three nights |
| D110 | Windows pages a stage that outgrows its card: fail as Linux does, or run slowly and say so | Not covered |
| The inference-era app | Remove `daemon/api/server.py`'s legacy app, `daemon/main.py` and their Docker service (D9, M1, M2) | Not covered |

## Parked until node-b or the Mac is back

Each item says what is done, what is left, and how to pick it up.

- **D118, live check (node-b).** Fixed and unit-tested (`debfa99d`): a generating stage reports at least every 20 s, so a long prefill is not taken for a dead stage. Left: the live repeat. Serve Qwen2.5-0.5B-Instruct at `seq_len` 32768 with a replica on node-b and send a ~30,000-token prompt (a needle prompt of 2,000 "Locker i holds the token x" lines); before the fix node-b's prefill took 108 s with no report and the 120 s stall clock moved the job mid-answer. Success: the answer comes from node-b, no "moved to other machines". The test drivers lived in a scratchpad lost on 2026-11-17's reboot; write the driver into `scripts/ops/` this time.
- **D110 (node-b, owner's call first).** Windows pages a stage that outgrows its card into system memory instead of failing; decide "fail as Linux does" or "run slowly and raise a problem code", then test on node-b.
- **S9 (any Windows machine with WSL 2).** `wsl-nat` and the WSL battery guard are tested on the kernel string only; run the worker inside WSL once.
- **D104, the two-laptop repeat (node-b).** Not reproduced in 11 namespace cuts (2026-11-18). On node-a and node-b over the cable, with `PYTHONFAULTHANDLER=1` in node-a's agent: pull the cable mid-step four times and SIGABRT any trainer alive 8 s after its error.
- **D108 follow-up (node-b).** Its usable 3.43 GB was measured with driver 555.97; re-measure after any driver update before trusting plans that put a long context there.
- **Mixed Linux and Windows pool regression (node-b).** Last passed 2026-11-09: cable cut and recovery (1.7B), D106 mirror over the cable, Yi-1.5-6B QLoRA split and served. Re-run on the next release candidate. node-b's `D:\Shareable-GPU` holds the `debfa99d` build (`6297e50c`), Qwen2.5-0.5B-Instruct and Yi-1.5-6B-Chat. Copy files over the cable: `scp -o HostName=169.254.237.120 ... win:D:/...` takes under a second for the 9 MB binary, the default `win` route is ~0.6 MB/s.
- **Windows installer (O13).** No NSIS bundle is built (no `makensis` on node-a); install and firewall rule need a real Windows run.
- **The Mac (D40: coordinates, never trains).** Exercised on 0.12.10. Re-check `install.sh` with `DSCP_BIN`/`DSCP_HOME` on `/Volumes/Mac` and the three LaunchAgents on the next release; the macOS desktop bundle needs Apple's SDK, so only CI's macOS runner builds it.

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
