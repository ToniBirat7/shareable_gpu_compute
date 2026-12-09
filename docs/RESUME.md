# Where we stopped: 2026-12-08, back after a three-week pause

Read [`DECISIONS.md`](DECISIONS.md) for what is settled and why.
Read [`research/OWNER_DECISIONS_2026-12.md`](research/OWNER_DECISIONS_2026-12.md) for what the backlog waits on, each with a recommendation.
Read [`reference/GOTCHAS.md`](reference/GOTCHAS.md) before touching the pool.
What each earlier session did, dated, is in [`reference/SESSION_LOG.md`](reference/SESSION_LOG.md).

## Hardware now (2026-12-08)

Available: node-a (this machine, RTX 3060 Laptop, 6 GB) and node-c (`gpu-vm` over Tailscale, RTX 5070, 12 GB; the pilot's units run there and are not touched).
Not available: node-b (the Windows laptop, GTX 1650 Ti), the owner's Mac, and the external Toshiba drive (no DSCP file lives on it since 2026-09-07).
GitHub's Windows and macOS CI runners are not those machines and stay in use.

## Who works on what

Three agents shared the work through `.convo/` (git-ignored, one file each): Claude operates the pool, fixes the backlog, merges and releases; Antigravity built the chaos and eval tooling and the first-user walkthrough; Codex took scoped feature slices (last on 2026-11-01).
Claude's last session was 2026-11-18; Antigravity reconstructed the state and cleaned the workspace on 2026-12-08.

## The repository (2026-12-08)

- `master` is the only line of development and is pushed.
- Kept on purpose: `claude/d20` (D20's producer, merged on the owner's yes), `claude/sync-uplink-2` (A8, measured and not merged: `research/RESEARCH_REGISTER.md`, `spikes/PILOT_DRY_RUN_RESULTS.md`), `hotfix/0.12.8` and `hotfix/0.12.9` (the pilot's release lines; tagged `v0.12.8` and `v0.12.9` on node-a, and neither tag nor `hotfix/0.12.9` is on GitHub), and the ten `research/*` branches (the only copy of the research corpus).
- Proposed for deletion on GitHub, waiting on the owner's word (every commit is in master, or the same patch is): `claude/split`, `claude/next`, `claude/backlog-2`, `-3`, `-4`, `claude/ci-audit`, `claude/s14-locks`, `claude/i22`, `claude/uplink-placement`, `claude/mac-doctor`, `claude/multiplatform`, `claude/tools`, `claude/windows`, `claude/first-hour`, `claude/public-releases`, `claude/app-pool`, `claude/runtime-progress`, `claude/n6-lost-group`, `claude/n6-lost-group-2`, `ag/chaos`, `ag/evals`, `ag/first-user` (its one commit cherry-picked as `3aa529fd`), `copilot/create-detailed-readme-file`, and `claude/sync-uplink` and `claude/sync-uplink-3` (the same patch as `-2`).
- Worktrees live in `$DATA/claude-wt/` and are removed once merged; build trees in `$DATA/dscp/` are rebuilt by the first `cargo build` or `test.sh` (a few minutes).

## The plan, in order

1. **W25, D23, M7: split the 3,000 to 7,000-line modules by service**, with the suites as the safety net.
   `daemon/api/orchestrator.py` is done (merged 2026-12-08): 5,492 to 2,736 lines, ten modules (`corpus`, `datasets`, `artefact`, `sync`, `replica`, `handover`, `devices`, `release`, and `transfer` with no routes).
   Pattern: a module with its own `router`, included beside the orchestrator's in `daemon/coordinator.py` and `daemon/api/server.py` and walked in `tests/integration/test_route_owners.py`; it imports `orchestrator as orch` and reads the coordinator's state as `orch.<name>` at call time (`reset_state` rebinds it); its own state is forgotten by a `reset()` that `reset_state` calls.
   Traps that each cost a red run: a test that reaches a moved name, or a name the moved code imports, in any of five forms (`orch.X = ...`, `setattr(orch, "X")`, `setattr("daemon.api.orchestrator.X")`, `patch("daemon.api.orchestrator.X")`, `from daemon.api.orchestrator import X`), and a Rust test that reads a Python constant by path (`worker/src/client.rs`); a reset kept where it was, in `reset_state` or in `configure_pool`; a name bound locally in the moved code is not the module's.
   `daemon/scheduler/jobs.py` begun: 6,995 to 6,232 lines, its module-level tail out as `assignments.py` (what a worker runs) and `outer.py` (outer sync's lock-free work, which imports the queue; the queue never imports it). What is left is `JobQueue`, one 5,400-line class: splitting it needs a decision first (mixins would make mypy refuse every cross-section call; a `Protocol` of the shared state, or moving each section's arithmetic to free functions over plain data, leaving thin methods), so it waits.
   `daemon/api/server.py`: 3,280 to 1,613 lines, its 38 stats and history routes out as `inference_stats.py` and `shard_stats.py`; the rest are closures over `create_app`'s settings and peers.
   `worker/src/client.rs`: 4,710 to 3,730 lines (`host.rs`: the card, driver and `nvidia-smi`; `assignment.rs`: what the orchestrator sends, with the tests of its shape). `worker/src/main.rs`: 7,284 to 5,777 (`provision.rs`, `doctor.rs`), each reading the crate root through `use crate::*` and taken back the same way, so call sites and tests are unchanged; a struct's fields read outside it need `pub(crate)`.
   Left: `JobQueue` (above), and `main.rs`'s agent loop and trainer supervision (about 3,500 lines), the next cut there.
2. **D43 is built** (approved 2026-12-08): D101/D103 dial order (all 12 `netns_pair.py --scenario pipeline` checks pass), D114 (`netns_chaos.py --scenario 13` 4 of 4; it found the rule too narrow, fixed in `787ad183`), D119 retention (`netns_pair.py --scenario linger --reps 8` 5 of 5 after three races it found were fixed), D100/D111 speed-aware split (unit-tested; a live two-machine run is on the owner's word).
   Still open with the owner: D20 (bfloat16 verification) and the smaller calls in [`research/OWNER_DECISIONS_2026-12.md`](research/OWNER_DECISIONS_2026-12.md) sections 6 to 8.
3. **0.12.12 is built and signed, not published** (2026-12-09): tag `v0.12.12` at `9b844d37`; Windows and macOS CI 48295109708 and release-build 48295117379 green on it; the eleven files in `dist/` and `dscp/releases/v0.12.12` (all `sha256sum -c` OK), notes in `.convo/release-0.12.12-notes.md`. Publishing is the owner's step: `cd dist && gh release create v0.12.12 * --repo ToniBirat7/dscp --title v0.12.12 --notes-file ../.convo/release-0.12.12-notes.md`. The desktop package's worker is a byte-different build of the same commit, since `release.sh` re-exports the dashboard (a new Next build id) on each pass. 0.12.11 is superseded and stays unpublished.
4. Two-machine GPU runs on node-a and node-c, beside the pilot, only on the owner's word: node-c's card is the pilot's.
5. Everything parked below, when node-b or the Mac is back.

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
