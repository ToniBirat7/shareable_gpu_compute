# DSCP - Decentralized Shareable Compute Protocol

Pools a university's idle GPUs (lab workstations + student laptops) for distributed training; NVIDIA cards only, on Linux and Windows, every CPU; a Mac installs and coordinates but never trains (D40).
**Start at [`docs/README.md`](docs/README.md)**, the index of every document. `docs/DECISIONS.md` is the authority: anything that contradicts it is stale.

## Direction
- Goal (D21): pre-training from scratch at 1-2B, and LoRA/QLoRA fine-tuning at 7-40B.
- Worker = Rust supervisor (`worker/`, a signed static binary) + embedded Python trainer (`worker/trainer.py`); orchestrator = the Python `daemon/`. Tier 1 (headless lab machine) first.
- Topology = G data-parallel groups x P pipeline stages, never one deep pipeline; split at layer boundaries, never at the CUDA driver (rCUDA rule).
- Desktop app (D31, `desktop/`) talks to the agent only through files in `$DSCP_HOME`, and imports the dashboard's components, never copies them.

## Commands
Every command, with flags: `docs/reference/COMMANDS.md`.
- Everything: `./scripts/ops/verify.sh` (`--fast` skips the torch image, the dashboard and the container stages).
- Tests: `./scripts/ops/test.sh uv run pytest tests/ -q` (`--torch` for the trainer tests); lint `./scripts/ops/test.sh uv run ruff check daemon/ tests/ scripts/`; types `... uv run mypy daemon/`.
- Pages: after `cd dashboard && DSCP_EXPORT=1 npx next build`, `uv run --extra dev pytest tests/integration/test_pages.py` on the host (Chromium against a demo pool; skipped in the test image). A dashboard defect is red there first.
- Worker: `cd worker && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test` (always from `worker/`: its `.cargo/config.toml` sets the target dir).
- Coordinator and join, end to end: `./tests/integration/test_coordinator.sh`.
- Windows and macOS (D40): only on a runner, `gh workflow run ci.yml --ref <branch> -f platform=windows+macos`; the other platforms' release binaries come from `release-build.yml`, taken by `DSCP_RELEASE_RUN=<run id> ./scripts/ops/release.sh` (commit nothing between the dispatch and the final pass: the run must have built HEAD).
- Two machines in namespaces: `uv run scripts/ops/netns_pair.py --scenario pipeline|sync|reach`; `netns_pilot.py` after any scheduler, barrier or credit change (`--takeover` after any change to D37).

## Strict rules
- **Nothing of this project starts at boot on node-a (owner rule).** Units there are on demand (`systemctl --user start|stop dscp-pilot-worker`); never `enable`, never `service install`, no timers or autostart entries.
- Every machine in a pool runs one version: the frame header is `!QBI`, and an old stage talking to a new one fails as `FrameTooLarge`.
- The release key has three committed public copies and a signature fixture; only `./scripts/ops/release.sh keygen` writes them, all four together.
- A condition a person can act on is a code in `daemon/problems.json`, raised with `status::raise`, never a sentence written where it happens.
- `@guarded` on every new public `JobQueue`/`WorkerRegistry` method (one shared RLock).
- Every state change goes through `JobQueue._persist` (the `dscp.audit` trail). Logging is `get_logger(__name__)`, never `print()`. `uv`, never pip.

## Gotchas
Full entries: `docs/reference/GOTCHAS.md`. Dated incidents: `docs/reference/INCIDENTS.md`.
- Always test through `test.sh` (it mounts `daemon/` and `tests/`); after a Dockerfile change, `docker compose build test-torch` first. Otherwise a false green.
- A new `SUPPORTED_MODEL_TYPES` entry needs a case in `tests/unit/test_architectures.py`.
- A moved runtime or coordinator pin needs `uv run scripts/ops/lock_runtime.py` and the new `worker/locks/` committed; `cargo test` fails until then.
- The worker binary carries only `.py`, `.json` and `.txt` from `daemon/` and the trainer (`worker/build.rs`).
- A new route needs a row in `tests/integration/test_route_owners.py`; a new `cfg` in `worker/src` a declaration in `desktop/src-tauri/Cargo.toml`; a new worker dependency a copy in `worker/fuzz`.
- The coordination order is one rule in two places: change `daemon/succession.json` first.
- A new column that names a file goes in `FILE_COLUMNS` (`Store._rebase`).
- Selftest fixtures (`worker/*.selftest.*`, `daemon/election.json`) are regenerated only by the commands their tests name.
- `core.filemode` is false: `git update-index --chmod=+x` on a new script.
- The repository path has a space (`New Volume`, NTFS, dirty after a crash); node-a's pilot home is `~/.local/share/dscp-office` on btrfs.
- A job's `model_name` is a path under `models/`; a Hub id falls back to its basename there, in the worker and the corpus build alike.
- CI runs on pull requests and by hand only, never on a push.
- Code under `cfg(windows)` compiles nowhere here: a Windows-only path that returns early leaves the rest unreachable there, which Windows clippy refuses.

## Conventions
- No agent co-author in commits. No em or en dash. One sentence per line in long Markdown.
- Don't hand-edit `.pulse/state.json` or `.wiki-*`.
