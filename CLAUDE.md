# DSCP - Decentralized Shareable Compute Protocol

Pool a university department's idle GPUs (lab workstations + student laptops) for distributed
training. Nvidia first; Apple Silicon in v2. Start with `docs/design/REQUIREMENTS.md`, then
`docs/DECISIONS.md`.


## Direction (current)
Read `docs/DECISIONS.md` (39 locked decisions) before changing anything.
- **Goal (D21):** two workloads, sized by arithmetic - pre-training from scratch at 1-2B, and
  LoRA/QLoRA fine-tuning at 7-40B - across a university's lab machines + student laptops.
- **Worker** = Rust supervisor (`worker/`, released as a signed static binary) + embedded
  Python/PyTorch runtime (`worker/trainer.py`).
- **Orchestrator** = the existing Python `daemon/`. Keep.
- **Tier 1 first** (headless lab-machine service), Tier 2 tray client later.
- Topology = G data-parallel groups x P pipeline stages. Never one deep pipeline.
- Distribute at **layer boundaries**, never at the CUDA driver level (rCUDA rule).
- **Wire + Wi-Fi (D28):** cable for heavy data, Wi-Fi for control, zero config via IPv6 link-local.
  E2E without a second machine: `uv run scripts/ops/netns_pair.py --scenario pipeline|sync|reach` (`reach` = a real firewall); a shaped gigabit
  switch `netns_switch.py [--train|--drill]`; the pilot's week in 25 minutes `netns_pilot.py` (run it after any
  scheduler, barrier or credit change; `--takeover` after any change to D37's election, follow or copy).
- **Desktop app (D31):** `desktop/`, Tauri tray + window over the agent; talks to it only through files
  in `$DSCP_HOME` (`status.json`, `paused`, `pair.request`, `agent-stop-<pid>`). Imports the dashboard's components, never copies.


## Key docs
**Start at [`docs/README.md`](docs/README.md)** - it indexes every document, maps how they relate,
and says which to read for which question. Not duplicated here so the two cannot drift.

`docs/DECISIONS.md` is the authority. If anything contradicts it, the other thing is stale.


## Commands (Python orchestrator)
- **Everything: `./scripts/ops/verify.sh`** (ruff, mypy, both test images, cargo, tsc, `audit.sh`; `--fast` skips
  the torch image, the dashboard and the two container stages, `wiped` and `image`). A new route needs a row in `tests/integration/test_route_owners.py`. `.github/workflows/ci.yml` runs most of `--fast` on pull requests only (2026-10-15); a push to master runs nothing.
- Tests: `./scripts/ops/test.sh` (wraps the compose run with every mount the suite needs).
  `--torch` swaps in an image with a CPU torch - without it the 25 trainer tests all skip.
- Lint / types: `./scripts/ops/test.sh uv run ruff check daemon/ tests/ scripts/` / `... uv run mypy daemon/`
- Run: `docker compose up daemon-bootstrap` (8000), `dashboard` (3000)
- Serve a model in OpenAI's shape: a job with `mode=generate`, `serve=true`, `batch` = conversations at once; clients use `/v1` with a `coordinator key add <name>` key (`docs/reference/API.md`).
- Orchestrator only (no GPU, no hivemind): `uv run scripts/ops/orchestrator.py --db data/orchestrator.db`
- Coordinator from the binary (D36): `dscp-worker coordinator` (port 47615; `invite`, `key`, `refuse`, `admit`, `link`, `secrets`, `backup`, `snapshot`, `takeover` = a standby in the pool's place, `reclaim` = the maker takes it back, D37; `upgrade` = signed release in, unit restarted, no drain), `service install --coordinator`;
  a machine joins with `dscp-worker join <link>` (writes `$DSCP_HOME/pool.json`, no secret), then `agent` or `service install`.
  E2E for both `./tests/integration/test_coordinator.sh`. The dashboard's static export it carries: `cd dashboard && DSCP_EXPORT=1 npx next build`.
- Worker release + installer: `./scripts/ops/release.sh` (static; see `docs/reference/DEPLOYMENT.md`, *Building a release*,
  for the two-pass order that puts the desktop `.deb` under the same signature)
- 2-node: `docker compose up -d daemon-bootstrap && ./scripts/ops/bootstrap-maddr.sh && docker compose up daemon-peer`
- Desktop: `cd desktop && npm install && ./scripts/sidecar.sh && npx tauri dev` (`npm run dev` alone = UI in a browser)
- Wire benchmark (needs torch, so the runtime's python): `$DSCP_PY scripts/ops/bench_wire.py` (one machine only);
  int8 boundaries (D32), cost and a same-seed quality A/B: `$DSCP_PY scripts/ops/bench_boundary.py cost|quality`
- What an AEAD costs a frame (no torch): `uv run scripts/ops/bench_seal.py`
- Fuzz the readers longer than `verify.sh` does: `uv run --with atheris scripts/ops/fuzz.py frame 600`; a finding lands in `fuzz-findings/`.
  The Rust ones (nightly and cargo-fuzz, so not in `verify.sh`): `./scripts/ops/fuzz_rust.sh [seconds] [target]`; `worker/fuzz` repeats the worker's dependencies, so add a new one there too; a new `cfg` in `worker/src` needs declaring in `desktop/src-tauri/Cargo.toml` too (it includes `pin.rs`, `hashid.rs`), which only the full `verify.sh` checks
- Two-laptop cable test: `docs/reference/CABLE_TEST.md`; `scripts/ops/link_check.py` (stdlib, any OS, Python 3.8+:
  keep it that way), `cable_compare.py`, and `cable_kit.sh` for the second laptop


## Gotchas
Dated incident log (measured facts, run costs, fixes): `docs/reference/INCIDENTS.md`. Operational
ones by topic: `docs/reference/GOTCHAS.md`. Evergreen ones below.
- **Adding a `SUPPORTED_MODEL_TYPES` entry means adding it to
  `tests/unit/test_architectures.py`**, which builds it tiny and requires the split path to
  reproduce the model's own forward. An entry the harness does not cover is a claim nothing
  checks. DeepSeek is out because MLA cannot be sized, not because it was forgotten.
- **The frame header is `!QBI`** (length, kind, CRC-32 over kind+payload). Changing it breaks the
  wire, and an old stage talking to a new one fails as `FrameTooLarge`, not as a mismatch - so
  every machine in a pool runs one version. The worker binary carries its own trainer and
  `daemon/` (`worker/build.rs`, unpacked to `$DSCP_HOME/src/`; only `.py`, `.json` and `.txt` are carried, so a file of another kind passes pytest and is missing from the binary); `DSCP_REPO` overrides that, and a
  stale override is now the only way to run a trainer from another version.
  A kind with `0x80` set is the same frame sealed (`wire.Seal`); `DSCP_SEAL=0` is for measuring, and
  `netns_pair.py` fails two checks under it on purpose.
- **A row names its file by an absolute path** (`adapters.path`, `resume.path`, `sync.*_path`). `Store._rebase` re-points
  rows at open when the file is under the database's own `shards/<job>/`; a new column that names a file goes in `FILE_COLUMNS`.
- **The order machines would coordinate in is one rule in two places** (`daemon/models/succession.py`,
  `worker/src/succession.rs`). Change `daemon/succession.json` first; both test suites read it.
- **`@guarded` is not optional on a new `JobQueue`/`WorkerRegistry` method.** One shared RLock
  (`daemon/utils/locking.py`); forgetting it is the only way to reintroduce the races, and
  `test_every_public_method_of_the_shared_state_takes_the_lock` is what catches that.
- A changed Dockerfile does not rebuild on `docker compose run`. `docker compose build test-torch`
  first, or you test the last image - the same false green the mounts exist to prevent.
- **Always mount `daemon/` and `tests/` when testing.** The Dockerfile bakes source at build time,
  so an unmounted run silently tests the last-built image and reports a false green.
- **The release key has three committed public copies** (`scripts/release-key.pub`,
  `worker/release-key.hex`, inline in `scripts/install.sh`) plus a signature fixture
  (`worker/release-key.selftest.sig`). Only `./scripts/ops/release.sh keygen` writes them, and it
  writes all four together. Editing one by hand makes every install and every `upgrade` reject
  every release; `cargo test` and `tests/integration/test_install.sh` are what catch it.
- **`worker/coord.selftest.json` is a statement the same pool signed** (`may_coordinate`); `tests/unit/test_statement.py` remakes it.
  `daemon/election.json` is the claims both sides count alike; remake it with the command in `tests/unit/test_election.py`.
- **`worker/pin.selftest.{hex,id}` are a certificate `Pool(bytes(range(32))).certificate()` made**, and its pool id.
  `tests/integration/test_sealed.py` holds them to `daemon/models/pool.py`; regenerate both together or the worker's pin test checks a stale file.
- **A new directory under `$DSCP_HOME/runtime/` starting with `.` is invisible to the worker.**
  That is deliberate - `provision` stages at `.staging-<pid>` and `.staging-` sorts before `py312` -
  so a runtime placed by hand must not be dot-prefixed.
- **A job's `model_name` is used verbatim as a path** under `models/`. Submitting
  `HuggingFaceTB/SmolLM2-360M` makes the worker look in `models/HuggingFaceTB/SmolLM2-360M`;
  the directories are named by basename. Submit `SmolLM2-360M`.
- **node-a's `DSCP_HOME` and the cargo `target-dir` are on the NVMe data partition**, not the
  external USB drive. That drive disconnected twice in four days and came back under a different
  device node, taking every open handle with it - and with them the trainer *and* its supervisor,
  mid-run, silently. Nothing a run or a build depends on lives there now. The partition is mounted
  at `New Volume`, so **the path contains a space**: `pool.sh` builds its launch env as an array
  because `env $env` word-splits. That partition is NTFS (ntfs3): a crash leaves it dirty, Linux then
  refuses to mount it and files went unreadable (2026-10-29), so the pilot home is `~/.local/share/dscp-office` (btrfs).
- **Nothing of this project starts at boot on node-a (owner rule, strict).** Units there are on-demand launchers
  (`systemctl --user start|stop dscp-pilot-worker`); never `enable`, never `service install`, no timers or autostart entries.
- CI runs on pull requests and by hand only, never on a push, while the repository is private (minutes). `cargo fmt --check` is enforced (root `rustfmt.toml`, 120 columns).
- **A release build replaces itself with its pool's version when turned away (D36, `test_align.sh`); a debug build never does** (`DSCP_ALIGN=1` forces it), so a dev build in `target/` is not overwritten.
- **`core.filemode` is false**, so a new script's exec bit is not recorded unless you run
  `git update-index --chmod=+x <file>`. Without it a clone cannot run `./scripts/ops/...`.
- **Build the worker from `worker/`.** cargo finds `worker/.cargo/config.toml` from the cwd, so a
  build from the repo root lands in `worker/target/` and everything else runs the old binary.
  The desktop has its own target dir (`target-desktop`): tauri-build copies the sidecar to `debug/dscp-worker`, which in a shared one silently replaced the worker's debug build.
- `ruff format --check` fails under ruff >= 0.16: code was formatted with 0.4.4 (pinned in
  `.pre-commit-config.yaml`) while `pyproject.toml` leaves `ruff>=0.4.4` unpinned.
- `get_settings()` is `lru_cache`'d; set env vars before first import. Tests override via
  `app.dependency_overrides[get_settings]`, not env vars (pydantic-settings JSON-parses list fields).
- `_state.inference_history` / `_state.shard_history` are set on the singleton after class
  definition. The autouse fixture clears them. `max_concurrent_tasks`, `min_peers`, `remote_peers`,
  `inference_timeout_s` live on `_state`, not cfg.
- Pydantic models used as FastAPI body params must be module level.
- `DSCP_LOAD_MODEL=0` skips GPU load in tests.


## Conventions
- A condition a person can act on is a code in `daemon/problems.json` (compiled into the worker,
  read by the coordinator), raised with `status::raise`; never a sentence written where it happens.
- `uv` for Python, never pip. No agent co-author in commits. No em dash. One sentence per line in
  long markdown. Don't hand-edit `.pulse/state.json` or `.wiki-*`.
- Logging goes through `daemon/utils/logging.py`: `get_logger(__name__)`, then
  `log.info("event name", field=value)`. Never `print()`. Lifecycle and money go to `dscp.audit`,
  which `JobQueue._persist` writes every job state change to - so a new state change path needs
  no new log line, but bypassing `_persist` loses the audit trail.
