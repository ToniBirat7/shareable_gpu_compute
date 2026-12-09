# DSCP Gotchas (full list)

Complete list moved out of CLAUDE.md on 2026-08-20.
The highest-impact entries stay inline in CLAUDE.md.

## Evergreen, moved from CLAUDE.md 2026-10-30

CLAUDE.md keeps a one-line form of the ones every session needs; these are the full entries.

- **A lockfile that changed elsewhere is not what a checkout runs.** `dashboard/package-lock.json` moved to Next 16.4.6 on 2026-11-18 in another worktree, and the main checkout's `node_modules` stayed at 16.4.1 for three weeks; its page tests passed against an old export, and only Next's own build refused it (2026-12-08).
  After a pull or merge that touches a `package-lock.json`, run `npm ci` in that folder before building; `scripts/ops/audit.sh` audits the npm trees with `--omit=dev`, so a full `npm audit` is what sees the build tooling.
- **Splitting a module: a test reaches a moved name five ways.** `orch.X = ...`, `setattr(orch, "X")`, `setattr("daemon.api.orchestrator.X")`, `patch("daemon.api.orchestrator.X")` and `from daemon.api.orchestrator import X`, and the same for a name the moved code imports (`accept_sync`, `merge_artefact_to`): patched where it no longer is, the test either raises or patches nothing and passes for the wrong reason.
- **A function moved out of a module reads that module's constants through its own import.** `monkeypatch.setattr(jobs, "SYNC_DEADLINE_S", -1.0)` changed nothing once the sync rounds moved to `sync_rounds.py`, which had imported the value; a test patches the module that reads the name (2026-12-09, `test_peer_sync.py`).
- **The test containers write to `/`, through Docker.** With `/` under about 2 GB free, `verify.sh`'s pytest died with `Fatal Python error: Bus error` while formatting a failure, and passed alone once space was back (2026-12-09). Check `df -h /` before blaming a red pytest; `docker builder prune -f` and the rebuildable `dscp-test-torch` image are this project's to free, everything else on `/` is the owner's.
- **A release's dashboard export names its build by the commit** (`dashboard/next.config.mjs`), so two passes of `release.sh` at one commit build the same worker byte for byte, and `release.sh` refuses a desktop package whose worker is not the signed one (D121). Committing between the passes breaks both.
  And one in Rust: `worker/src/client.rs` reads `MAX_DATASET_BYTES` from the Python source by path, so `cargo test` is part of checking a Python split.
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
- **A job's `model_name` is a path under `models/`, and a Hub id falls back to its basename.**
  `HuggingFaceTB/SmolLM2-360M` is looked for at `models/HuggingFaceTB/SmolLM2-360M`, then at
  `models/SmolLM2-360M`, and fetched to the first when neither exists (U19). A bare basename
  cannot be fetched (no `/`) unless `DSCP_MODEL_REPO` names the repo.
  The worker (`local_model_dir`) and the coordinator's corpus build (`_corpus_builder`) look the same way; change both.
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
- **The netns harnesses find binaries, models and the runtime under `DSCP_DATA`, which defaults to the checkout's parent** (`netns_switch.DATA`).
  From a worktree under `claude-wt/` every home then links to a `bin/` that is not there and each worker exits at once ("timed out waiting for three workers"); set `DSCP_DATA="/run/media/tonibirat/New Volume"`.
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

- **A worker's first minute must cost nothing that waits on the network.** `register()` used to end with the cable search (every wired address the coordinator advertises, 3 s each): from a machine on a tunnel that is 174 s with no "registered" and no heartbeat, the detector reads 80 s of it as suspect, and a served job planned meanwhile is re-planned onto one machine and rejected (W30, 2026-11-07). Anything slow goes on its own thread after the heartbeat starts; a netns pool never shows this because every address there answers.
- **A test that mixes its own clock with the registry's real one passes on a laptop up for days and fails on a runner booted minutes ago**: `time.monotonic()` is small there, so a registration at 0.0 followed by heartbeats at `CLOCK - 300` (negative) reads as dead, and a registration on the real clock reads as silent at the test's 1061 s. Register and beat on one clock, and beat up to the real now where admission asks the registry itself (`try_admit_group`). Reproduce with a pytest plugin that offsets `time.monotonic` to start at 250 s.

## Older entries

- `uv sync` resolves PyTorch CUDA 12.4 automatically on Linux via `[tool.uv.sources]`.
- `get_settings()` is `lru_cache`'d - env vars must be set before first import.
- `/inference` wired in Sprint 2; `DSCP_LOAD_MODEL=0` skips GPU load in tests.
- Old `src/` directory is the pre-migration skeleton; safe to remove after verification.
- `tool.uv.dev-dependencies` is deprecated; move to `dependency-groups.dev` in future.
- `max_concurrent_tasks` is stored in `_state.max_concurrent_tasks` (not cfg) - PATCH /config updates it live; autouse fixture resets it to 0 between tests.
- `min_peers` is stored in `_state.min_peers` (not cfg) - PATCH /config updates it live; autouse fixture resets it to 0; _peer_refresh_loop reads _state.min_peers each cycle so patches take effect on next DHT tick.
- ConfigPatch uses `Field(ge=...)` bounds: max_requests_per_minute ge=1, max_concurrent_tasks ge=0, min_peers ge=0 - negative values return 422 automatically.
- `_state.inference_history` is `deque(maxlen=100)` initialized on the singleton after class definition - not a class attribute; autouse fixture calls `.clear()` between tests.
- `_state.shard_history` is `deque(maxlen=50)` initialized the same way; autouse fixture calls `.clear()` between tests.
- `_state.shard_count` and `shard_total_latency_ms` are int/float on the class - also reset by autouse fixture.
- Pydantic models for request bodies (e.g. ConfigPatch) must be at module level - inner-function models get classified as query params by FastAPI's `get_type_hints()`.
- `dscp history --job-id X` calls GET /inference/history/{job_id}; without --job-id calls GET /inference/history?limit=N.
- `dscp history --model SUBSTR` passes ?model= filter; `--since TS` passes ?since= timestamp; both can combine with --limit.
- `_state.remote_peers` is also reset to `[]` in the autouse fixture (added Sprint 81 after test ordering bug).
- In `/inference/stats`, the `by_model` loop uses `mname` not `model` - avoid shadowing the `model` query param (found Sprint 91).
- `GET /tracker/scores ?sort=` validated against enum: reliability|latency|failures; invalid → 422 (same pattern as `?status=` on /inference/history).
- `GET /inference/stats ?model=` returns `model_filter` field in response so callers can confirm what filter was applied.
- Pydantic models used as FastAPI body params must be module-level - inner-function models get misclassified as query params (hit in Sprint 31 with ConfigPatch).
- `_timeout_aiter()` uses `asyncio.timeout()` (Python 3.11+); raises `TimeoutError` (not `asyncio.TimeoutError` directly) - caught by `except Exception` in dispatch_stream fallback.
- `GET /tracker/scores ?max_latency=` keeps only nodes where `avg_latency_ms` is not None AND <= threshold - nodes with no latency data are excluded (mirrors `?max_latency=` on /peers).
- `GET /shard/history/by-caller` registered before `GET /shard/history` (literal before param); `GET /inference/history/by-model`, `by-status`, `by-hour`, `by-node` all registered before `/{job_id}`.
- `/shard/history/by-caller` and `/inference/history/by-model` use `sorted()` on latencies before p95 calc - list is sorted in-place variable, not the original accumulator.
- `GET /version` git_commit: subprocess fallback to `"unknown"` on any exception (git not available in container without `.git` dir).
- `GET /inference/history/by-node` counts a job once per node_id in node_path - a job with 2 nodes increments both node counts; avg_latency is the inference job latency, not per-node shard latency.
- `GET /inference/history/by-hour ?hours=N` computes cutoff relative to the most-recent job's completed_at (not wall clock) - tests can inject arbitrary timestamps and still get deterministic windowing.
- `GET /network/summary` swarm_avg_latency_ms/swarm_avg_reliability: None when no peers have tracker history (freshly discovered peers with no measurements are excluded).
- `inference_timeout_s` is stored in `_state.inference_timeout_s` (not cfg) - initialized from cfg at startup; PATCH /config updates live; /inference + /shard read _state; autouse fixture resets to 30.0.
- `price_per_gpu_second` is stored in `_state.price_per_gpu_second` (not cfg) - initialized from cfg at startup; PATCH /config updates live (gt=0); /inference, GET /config, GET /credits all read _state; autouse fixture resets to 0.001.
- `dscp config-set` coerces values: `true`/`false` → bool, integer strings → int, float strings → float, else string; `inference_timeout_s=60.5` sends float correctly.
- `GET /shard/stats caller_count`: distinct non-None caller_node_id values in ring buffer; resets when ring buffer clears.
- `GET /peers ?max_failures=N`: keeps peers where tracker failures == 0 is fine, and peers with no tracker data (failures key missing) also pass since `p.get("failures") or 0` returns 0.
- `GET /inference/history ?max_latency=N`: excludes jobs with no `latency_ms` key (None → not counted). `?min_latency=N` includes them as 0 via `(j.get("latency_ms") or 0.0)`.
- `GET /inference/history/by-model` min/max latency: from the sorted latency list - `lats[0]` and `lats[-1]`. None when no latency data for that model.
- `GET /network/summary` min/max_reliability_peer: None when no peers have tracker reliability data. min = worst (lowest reliability), max = best (highest).
- `dscp config-set` type coercion order: bool check first ("true"/"false"), then int, then float, then string - ensures `rate_limit_enabled=true` sends bool not string.
- `GET /tracker/scores` best_node/worst_node: computed from rel_rows (nodes with non-None reliability only). None when no tracker data. best = max reliability node_id, worst = min.
- `GET /inference/history/by-model` spot_check_pass_rate: tracks pass/fail from spot_check field ("pass"/"fail"), ignores unchecked. None when sc_total == 0.
- `GET /peers ?min_reliability=R`: uses `(p.get("reliability") or 0.0)` - peers without tracker reliability data get 0.0 and are filtered out when R > 0.
- `GET /inference/stats` min/max latency: `lats[0]` and `lats[-1]` from sorted latency list; None in empty response.
- `_state.price_per_gpu_second` autouse reset to 0.001 - same pattern as inference_timeout_s = 30.0.
- `GET /inference/history ?sort=`: 4 values: newest (reversed deque, default), oldest (deque order), latency_asc, latency_desc. Invalid → 422. Same pattern on /shard/history.
- `GET /inference/history/minimal` and `/shard/history/minimal` registered before their param counterpart (`/{job_id}` / `/export`); FastAPI requires literal routes first.
- `GET /inference/history/by-caller` uses `caller_node_id` field (not `node_path`); anonymous callers get "anonymous" key.
- `GET /diagnostics active_callers`: `len(_state.rate_limiter.all_callers())` when rate limiter active; 0 when None. `all_callers()` skips keys with empty trimmed window (stale callers not counted).
- `GET /diagnostics/minimal shard_count + inference_history_count`: O(1) - `_state.shard_count` (int) and `len(_state.inference_history)` (deque). No ring-buffer scan needed.
- `GET /peers/summary` registered before `GET /peers/{node_id}` - FastAPI route ordering: literal "summary" must come before path param `{node_id}`.
- `GET /inference/history/by-model ?since=`: falls back to `j.get("timestamp") or j.get("completed_at") or 0.0` - checks both field names for cross-sprint compat.
- `GET /inference/history/by-caller ?since=` and `/by-node ?since=`: same fallback pattern (timestamp → completed_at → 0.0). ?since= returns `since` field in response.
- `GET /shard/history/by-caller ?since=`: uses `completed_at` field (shard records use `completed_at`, not `timestamp`).
- Shard history records include `model_name` field (added Sprint 304 from `req.model_name`); older ring-buffer entries without it fall back to `"unknown"` in by-model grouping via `s.get("model_name") or "unknown"`.
- `dscp peers` now passes filter/sort params (?min_vram, ?max_latency, ?max_failures, ?min_reliability, ?sort); no-filter calls pass `params=None` (not empty dict) to avoid empty query string.
- `dscp infer-stats --model` now passed to main GET /inference/stats call as well as --by-status/--by-hour/--by-model.
- `GET /inference/stats/by-hour`: separate from `/inference/history/by-hour` - aggregates stats (avg/p95 only) per bucket rather than raw job records. Registered before /rate-limit/status.
- `dscp infer-stats --by-hour`: `p_infer_stats` named parser (was bare `sub.add_parser`); now accepts `--hours N` and `--model SUBSTR` flags.
- `GET /peers/summary degraded_count`: peers with `reliability < degraded_threshold` from tracker; peers with no tracker data (reliability=None) are NOT counted as degraded.
- `GET /tracker/scores` swarm_avg_*: computed from filtered rows only (after applying ?min_reliability, ?max_latency, ?max_failures) - filtered view, not global tracker state.
- `GET /health` tracker_node_count: `_state.dispatcher.tracker.dump()` length; requires explicit `_state.dispatcher = None` guard in tests (autouse does not reset dispatcher).
- `GET /inference/history/by-status` avg_latency_ms_* keys: one per bucket status (passed/failed/unchecked); None when bucket has 0 jobs with latency data.
- `POST /peers/refresh` previous_count: captured before refresh; dht=None path returns previous_count=0. Tests that set _state.dht must restore it in finally block.
- `GET /rate-limit/status` disabled path: returns window_seconds=60 hardcoded (60s is the global sliding window - same as the enabled path's RateLimiter.window).
- `GET /version` platform/arch: uses Python's `platform.system()` and `platform.machine()` - "Linux"/"x86_64" in container; "unknown" fallback not needed (these never throw).
- `GET /shard/history/by-model + /shard/stats/by-model ?model=`: substring filter applied before grouping; `model_filter` field echoed in response. Same pattern as `?model=` on `/inference/history/by-model`.
- `GET /shard/stats/by-hour + /shard/history/by-hour ?model=`: applied after `?caller=` filter; `model_filter` echoed in response. Both by-hour endpoints now support `?caller=` AND `?model=`.
- `dscp shard-stats --by-layer` output: shows avg/p50/p95/p99/min/max per row (p50 added Sprint 311 to match API Sprint 267).
- `dscp tracker` output: shows avg/p50/p99/min/max/total/samples per node (total added Sprint 312 to match `dump()` Sprint 274).
- `?model=` on `dscp shard-stats/shard-history --by-model`: uses `getattr(args, "model", None)` - a separate `--model` arg on p_shard_stats/p_sh parsers, independent of `--caller`.
- `GET /inference/stats/by-hour ?caller=`: filters jobs by `caller_node_id` substring (case-insensitive) before hour bucketing; `caller_filter` echoed in response. `dscp infer-stats --by-hour --caller SUBSTR` wired.
- `GET /inference/history/by-hour ?caller=`: same pattern; `dscp history --by-hour --caller/--model` both wired (both params already exist on p_hist).
- `GET /inference/history/by-status ?caller=`: applied after `?model=` and `?since=` filters; `caller_filter` echoed in response. `dscp history --by-status --caller` wired.
- `?caller=` filter sweep (Sprints 322-330): added to `/shard/history/by-caller` (?model=), `/inference/history/by-caller` (?model=), `/inference/history/by-node` (?model= + ?caller=), `/inference/stats/by-node` (?caller=), `/inference/history/by-model` (?caller=), `/inference/stats/by-model` (?caller=), `/shard/stats/by-model` (?caller=), `/shard/history/by-model` (?caller=), `/shard/stats/by-layer` (?model= + ?caller=).
- `GET /shard/stats/by-layer` now accepts ?model= and ?caller= - pre-filters shard_history before grouping by layer range; `model_filter` + `caller_filter` echoed in response. CLI: `--model` + `--caller` passed as `params` dict (None when empty).
- `GET /inference/history/by-model ?caller=` and `/inference/stats/by-model ?caller=`: filter by `caller_node_id` substring before grouping by model name; `caller_filter` echoed in response. CLI: `--caller` wired into `--by-model` block on p_hist/p_infer_stats parsers.
- Filter parity sweep (Sprints 332-342): all analytics/history/stats endpoints now support `?model=`, `?caller=`, `?since=` where applicable. Exceptions: single-record endpoints (`/{job_id}`), action endpoints (refresh/stop), peer/network endpoints (these filter by VRAM/latency/reliability, not model/caller/since).
- `GET /shard/stats ?model=/?caller=/?since=`: only scopes ring-buffer "recent_" fields; all-time stats (`total_shards_served`, `avg_latency_ms`, `total_latency_ms`) remain unfiltered global counters.
- by-hour endpoints `?since=` vs `?hours=`: `?since=TS` is an absolute cutoff; `?hours=N` is relative to the most-recent record's timestamp. Both can combine - since is applied first, then hours window from whatever remains.
- by-caller endpoints `?caller=SUBSTR`: filters the shard/job records before grouping - so only entries matching caller_node_id substring are bucketed; used to narrow the grouped output to a specific caller substring. Not the same as grouping by caller (which always happens).
- `GET /inference/history/by-model ?model=SUBSTR`: substring filters model names before grouping - effectively shows only matching model rows in the by-model output. Echoes `model_filter` in response.
- `/shard/history/minimal` and `/inference/history/minimal`: now accept `?model=`, `?caller=`, `?since=` (Sprint 338); both CLI `--minimal` blocks wire all three flags; filter applied before the `cap` limit.
- `GET /inference/stats` now accepts `?caller=` + `?since=` in addition to `?model=` (Sprint 333); all three echoed in response as `model_filter`/`caller_filter`/`since`.
- CLI export blocks (`--export`): wire `?model=`, `?caller=`, `?since=` filters via `exp_params` dict (Sprint 343); `params=None` when dict is empty to avoid empty query string.
- Prometheus conditional blocks: `if hist_latencies:` - already sorted list; `[0]` = min, `[-1]` = max (Sprint 346). Both always-on (avg, shard_avg, readiness, active_callers) and conditional (p50/p95/p99/min/max) gauges coexist.
- `GET /diagnostics spot_check_pass_rate`: counts `spot_check == "pass"` and `"fail"` from ring buffer; None when sc_total == 0. Ignores unchecked entries (no spot_check field). Same pattern used in /health, /metrics, /network/summary.
- `GET /inference/stats/by-status count_pct`: `round(cnt / total * 100, 1)` per row; None when total == 0 (no jobs). Same pattern on /inference/history/by-status as `count_pct_passed/failed/unchecked`.
- `count_pct` on by-hour endpoints: `total_count = sum(b["count"] for b in buckets.values())` computed before result loop; `round(b["count"] / total_count * 100, 1) if total_count else None` per bucket. Same on all 4 by-hour endpoints (Sprints 367-370).
- `count_pct` on grouped by-model/by-caller/by-node endpoints: `total_count = sum(e["count"] for e in <map>.values())` computed before rows loop; added to each row. 10 endpoints covered (Sprints 371-380). Note: `shard_stats_by_model` uses `rows_sm` variable not `rows`; both need `total_count` before the loop.
- `GET /shard/stats/by-model + /shard/history/by-model top_caller`: caller_node_id with max shard count for that model; "anonymous" when caller_node_id is None; None when no shards for model (impossible since loop only adds entries with shards).
- `GET /diagnostics active_tasks_pct`: `round(active_tasks / max_concurrent_tasks * 100, 1)` when max_concurrent_tasks > 0; None when max = 0 (unlimited mode).
- `total_in_buffer` on grouped endpoints (Sprints 415+): `len(_state.inference_history)` or `len(_state.shard_history)` - unfiltered ring-buffer size returned alongside filtered grouped rows so callers can see filtering impact.
- `spot_check_count + spot_check_pass_rate` on by-node/by-caller/by-hour (Sprints 412-416): tracks `sc_total/sc_passed` per entry in accumulator; pass_rate = `round(sc_passed/sc_total, 4) if sc_total else None`. Shard endpoints do NOT get these fields (shard records have no spot_check_passed field).
- `caller_count/model_count` on by-hour endpoints (Sprints 417-418): `len(callers_dict)` / `len(models_dict)` per bucket - distinct unique counts, not sum of raw entries.
- `caller_count/model_count` on by-status endpoints (Sprint 419): `/inference/stats/by-status` uses per-row fields (row-based format); `/inference/history/by-status` uses flat `caller_count_passed/failed/unchecked` keys (flat-key format matching existing by-status pattern).


## The three-machine pool is not fully connected, and the planner does not know it

Measured by connecting, not by reading firewall rules. Neither laptop has passwordless sudo, so
the rules cannot be read non-interactively anyway. `refused` and `timeout` are different answers:
refused means the host replied and nothing was listening, so **the path works**; timeout means the
packet vanished.

**2026-09-03, after opening node-a's ufw to the subnet on 47600-47620:**

| dial from -> to | node-a (.123) | node-b (.22) | node-c (.233) |
|---|---|---|---|
| **node-a** | - | timeout | **reachable** |
| **node-b** | **reachable, all ports** | - | **reachable** |
| **node-c** | **reachable, all ports** | timeout | - |

Before that rule, node-b reached node-a on 47600 alone and node-c reached neither. The rule is
`ufw allow from 192.168.10.0/24 to any port 47600:47620 proto tcp`.

**Only node-b is unreachable inbound now**, and it is the one machine nobody here administers.

Three things this settles:

- **There is no AP isolation on this network.** node-b reached node-a on 47600 even before the
  rule, and client isolation drops layer 2 in both directions. Every block here is a host
  firewall. That matters because D8 chose relay-first *on the assumption* that hole-punching would
  fail under AP isolation; on this network it would succeed, and a relayed data plane would be
  unusable anyway - the three-stage Qwen3-4B run moved 503 MB per step per boundary.
- **node-a's ufw was scoped to node-b's address.** `_link_owners` puts link `j` on `base + j`, so a
  plan asking node-a to answer two links asks it to bind 47601, which the old rule dropped. The
  range now covers it.
- **The orchestrator still cannot live on node-a**: nothing opened port 8000, and the rule
  deliberately covers the data plane only. The runbook keeps it on the anchor.

`solve()` orders stages by measured throughput and now prefers anchors interior, but **nothing
models reachability**. An unreachable pair is not slow, it is impossible, and the planner cannot
tell the difference: an absent link is read as unmeasured, and unmeasured is treated as free by
the ordering. A plan built across an unreachable pair fails as a stage hanging on connect.

## A 12 GB card behind 7 GB of host RAM

node-c has the most VRAM in the pool and, until the streaming loader, could not take any job
needing more than one stage. `from_pretrained` materialises the whole model in host memory and
only then can it be sliced, so host RAM set the ceiling and the planner - which sizes against
VRAM alone - had no idea.

Fixed in `_load_stage_streaming`: build on meta, prune there, stream the survivors. But **the
planner still does not model host RAM**, so the same class of mismatch can return through any
other path that materialises a whole model.

## Nothing on the orchestrator may hold a whole model (the streaming rule)

The same 7 GB is the ceiling on the *orchestrator*, and D21's full-weight workload walks straight
into it: a 135M shard is 269 MB and three groups upload at once. Every path that once held a whole
model now streams, and each was found by a live run rather than by a test.

| path | what it did | what it does |
|---|---|---|
| adapter upload | buffered a `list[bytes]`, then a SQLite blob | streams to a file, row keeps a path |
| sync upload | the same | the same |
| DiLoCo averaging | `apply`, measured at **9.1x the model** | `apply_to`, chunked inside a tensor |
| first outer step | `seed`, took node-c 1.1 GB to 4.0 GB | `seed_to`, same chunked loop |
| global weights + momentum | one SQLite row, 200 MB per step | files, atomic rename |
| artefact merge | whole model in memory | `merger.merge_to`, an 8 MB buffer |
| checkpoint freeze | ~2x the model, on **every recovery** | `merge_to` |
| artefact and resume download | `Response(content=...)` | `FileResponse` |

Three things about this that cost real time:

**The chunk is taken inside a tensor, not at its boundary.** Per-tensor streaming looks
sufficient and is not: SmolLM2-135M's embedding is 56.6 MB in bf16, so its working copies come to
679 MB at three groups, and a 1-2B embedding is several gigabytes. The embedding is always the
largest tensor and always the one that breaks it. Measured: one 2M-value tensor at a 0.26M chunk
peaks at 9.3 MB, and the peak tracks the chunk rather than the model.

**An ingress left un-streamed silently disables all of it.** `_stream_outer_step` locates its
inputs by path, so when `upload_sync` was still buffering, every outer step took the in-memory
route and the only symptom was the orchestrator at 4.45 GB of RSS until phi-accrual declared the
whole pool dead. It logs `averaging in memory` and names the shards that are not files now.

**`adapter_shards()` returns models. Call it only where models are used.** Four callers wanted
*facts* about the shards - who has arrived, which groups are complete, what step they are for -
and got every byte. The worst was `sync_open`, the stall-clock check: it asked "is anyone waiting
at the barrier?" by loading three 269 MB shards, and the dispatcher asks that on every tick. That
is 807 MB allocated and discarded every ten seconds for a boolean. Ask `adapter_meta` unless the
weights themselves are the answer.

`MAX_ADAPTER_BYTES` is 1 GB, and the number is what is left rather than a round figure:
`download_sync` still slices the global weights in memory, which is one model.

## The worker's connection pool must let go before the orchestrator does

`uvicorn.run` closes an idle keep-alive connection after `timeout_keep_alive`, which defaults to
**5 s**. reqwest keeps a pooled connection for **90 s**. So every request made more than five
seconds after the previous one was handed a socket the server had already closed, and reqwest
reported it as `error sending request for url` - a message that reads like a dead network on a
network that is idle and fine.

Measured against the live orchestrator from node-a, one connection, varying the idle gap:

    0 s idle  -> 200
    3 s idle  -> 200
    8 s idle  -> RemoteDisconnected
    next req  -> 200        (a fresh connection)

The assignment poll interval is longer than the keep-alive, so it failed essentially every time. It
only became fatal above one group: a missed poll is a missed heartbeat, phi-accrual calls the
machine dead, recovery re-plans, and a job whose stages are all healthy is rejected.

`KEEPALIVE_S` is stated in `scripts/ops/orchestrator.py` rather than inherited, and
`worker/src/client.rs` reads it in a test and asserts `POOL_IDLE_TIMEOUT` is smaller. **Raising
either one alone breaks the pairing**, which is why the test reads one from the other.

## Asking about the outer step must not read the outer step

`Store.get_sync` reads both blobs unconditionally, and since the bytes moved to disk that means
`Path.read_bytes()` on the global weights **and** the float32 momentum - 1.45 GB on a 360M run. Six
of its nine callers wanted `outer_step` and nothing else, and one of those answers `GET /jobs/{id}`,
so a dashboard poll read two models to report three numbers.

`download_sync` compounded it. `sync_fetch_to` returns `None` for "the step is still open" and `-1`
for "this job's weights are still a database blob"; the code fell through on both, so every poll of
an open barrier went on to `sync_fetch` and read the global weights to discover it had nothing to
return. An open barrier is the normal state for as long as the slowest group takes.

Measured: the orchestrator went from **50,428 KB to 1,813,268 KB** with swap at 1,681 MB, on a
7.7 GB machine that was also running a trainer. It then stalled for seconds, every worker's poll
timed out, and four consecutive two-group runs were rejected with every stage healthy.

**Use `sync_meta`.** `get_sync` is for the two callers that genuinely want the bytes. This is the
same rule as the streaming rule above and the same mistake `adapter_shards` made: ask for facts
about the state, not for the state.

## A machine is not dead because the orchestrator was busy averaging

Two windows, and the second one is easy to miss.

`sync_open` covers the barrier - somebody has arrived and somebody has not - and the stall clock
already knows not to condemn a job for silence while it is true. But `sync_open` goes false the
instant the *last* group arrives, and what follows is the averaging and then a slice served to every
stage: the busiest the orchestrator ever is.

Measured: both groups reached step 149 of a `sync_every` of 150, the step closed correctly, and
node-a was dropped **while fetching its averaged slice**. It asked and was told
`409 node-a is not a stage of job ...`, because the re-plan had already removed it.

A stage that has just finished interval `k` sits at step `k * sync_every - 1` until it has the
averaged weights, so `_at_a_sync_boundary` covers that whole window and closes by itself when the
stage reports again. A machine that really did die is still caught by the stall clock.

## A re-plan of a running job cannot see the memory that job is using

`nothing left that can hold this job: stage 1 on node-a needs 2.27 GB but only 1.80 GB is usable` -
on a machine that was at that moment training that job, holding 3 GB of it. `vram_free_gb` is what
the worker reports while it trains, so the job's own footprint counts as unavailable, and **recovery
of a healthy running job can never succeed on the machines already running it.** Every attempt ends
in a rejection rather than a re-plan. Open.

## A worker whose home is on removable storage dies with the bus

node-a's `DSCP_HOME` was on an external USB drive. Twice in four days it dropped off the bus and
came back under a **different device node** - `sda` to `sdb` - which the automounter re-mounted at
the same path while every open file handle became invalid.

The second time it happened mid-run, 35 minutes into a 1000-step two-group job:

    16:35:28  Buffer I/O error on dev sda1, logical block 579914752
    16:35:28  exFAT-fs (sda1): error, failed to access to FAT (entry 0x0022a2a3)

It took the trainer **and the supervisor**, because both binaries and the whole Python runtime live
under `DSCP_HOME`. The agent left no message: it did not fail, it ceased. From the orchestrator the
symptom was a stage frozen at one step number while its peer waited at a barrier.

**The recovery was correct and worth recording**, because it is the trade the sync-window gates
make. The gates held the job through the exchange, then the stall clock condemned a machine that
had genuinely died, and the job restarted **from step 399 - the last outer sync, not from zero** -
and trained on with the surviving group. A widened timeout that still catches a real death is the
whole claim, and this tested it on hardware rather than on a fixture.

Everything a run or a build depends on is now on the NVMe partition. Cold `import torch` went from
**53.7 s to 5.3 s** in the move, which is the same finding from the other side: that drive was
never fast either.

**The path contains a space** (`New Volume`), which broke one thing immediately: `pool.sh` passed
its launch environment as a string to `env $env`, relying on word splitting to separate the
assignments, and the split fell inside the path. It builds an array now. Anything else that
interpolates `DSCP_HOME` unquoted has the same bug.

## A laptop GPU cannot sustain full-weight training under D18's default

node-a's RTX 3060 Laptop reaches **85 C at 104 W and 97-100% utilisation** on a 362M full-weight
run, with no throttle reported by the driver. `DEFAULT_TEMP_C` is 85, so the guard fires - correctly.
D18's default and D21's pre-training workload are simply in conflict on a laptop, and
`DSCP_GUARD_TEMP_C` is the operator's dial.

Separately, **`sw_thermal_slowdown` is not a temperature** and is no longer read. It fired at 55 C
on node-b and at 73 C on node-a; its cumulative counter matches `SW Power Capping` exactly
(49,889,011 us each) while `HW Thermal Slowdown` sits at 0. It is a driver clock policy filed under
a thermal name. The thermometer and the hardware thermal slowdown are what stop a run now.

A yield also **says which signal fired**, in the worker's own log. It used to travel to the
orchestrator over the heartbeat and be logged nowhere, so a machine that yielded read as `yielded`
on the dashboard and as nothing at all locally.

## A stage waiting at the outer sync is not a stalled job

The barrier is the longest a healthy stage is ever deliberately idle - the trainer allows it
`--sync-timeout`, 600 s - against a 120 s stall clock. The first outer sync that ever actually ran
was failed for waiting, with all three groups healthy and holding at step 19.

`sync_open` is the exemption, and it only applies while somebody has arrived and somebody has not.
A job where nobody has reached the boundary is still judged by the ordinary clock, and a stage that
genuinely dies at the barrier is still caught at 600 s.

## Averaging under the shared lock reads as the whole pool dying

`diloco.apply` takes 13.7 s for a 33.4M model across three groups, linear in parameters, and it
used to run inside a `@guarded` method. Heartbeats are metronome-regular at 30 s, so the
phi-accrual detector sees a 14 s stall as an enormous outlier and marks **every machine unhealthy
at once**; recovery then re-plans against an empty registry and rejects a job whose three stages
are training perfectly well.

`accept_sync` is a module-level function for exactly this reason. Every `JobQueue` method takes the
shared lock and `test_every_public_method_of_the_shared_state_takes_the_lock` keeps it that way, so
the expensive half cannot live on the class. The shard is stored under the lock, the arithmetic
runs with it released, and the result is committed under it again.

## huggingface_hub has no download timeout by default

Two stalls on node-b on the office uplink, each dead for over five minutes with the process alive
and the connection open. `du` on the target directory does not show it: with `local_dir=`, bytes
land in `.cache/huggingface/download/*.incomplete` and are renamed at the end. Count those to see
real progress. Downloads resume, so a stall costs time and not bytes.

## The first assignment poll after registering fails

Consistently, on every worker, once. It self-heals on the next poll five seconds later and the
orchestrator logs a 200 for the same request. Cosmetic, but it looks like a fault in the log at
exactly the moment someone is watching a demo start.

## A pool with one Tier 1 machine can never run a pipeline

`admit()` sizes a job against the Tier 1 machines alone (D16), and `solve()` splits only when a
model does not fit (D6). Together: if the model fits the anchor, it gets one stage; if it does
not, admission refuses it. There is no model in between, so multi-stage always needs at least two
anchors. Neither decision says this on its own, and the rejection reads as a capacity problem
when it is really a pool-composition problem:

    Tier 1 alone cannot hold this job: stage 0 on node-c needs 12.33 GB but only 11.85 is usable

The test bed works around it by declaring node-b Tier 1 as a stand-in for a second lab machine.
That is a test-bed choice, not a claim about a volunteer laptop.

## The planner counted weights and called it memory

Until 2026-08-26 `bytes_required` was weights plus a KV-cache proxy. Training memory - the
activations autograd keeps for the backward pass, and the logits - was not modelled at all. On
Qwen3-4B at bfloat16 that was **8.08 GB planned against 11509.3 MB measured, 42% under**.

Now modelled, and calibrated against three measurements rather than derived. Two things that are
easy to get wrong:

- **Activations live at the compute precision, not the storage precision.** A quantised base
  still computes in bfloat16, so sizing a QLoRA job's activations at nf4's half byte understates
  them fourfold, on exactly the part of the job quantisation does not shrink.
- **1F1B keeps `P - i` micro-batches alive at stage `i`,** and the backward pass reads all of
  them. Charging one micro-batch understates a first stage by a factor of P.

It is fitted to one architecture. A block shaped differently will be mis-sized, and the failure
is an OOM the planner did not predict.

## `CREATE TABLE IF NOT EXISTS` does nothing to a table that exists

So a column added to `SCHEMA` reaches new databases and never old ones, and the next startup dies
in `_restore` on a `KeyError` for a column the schema plainly declares. Adding `steps` and
`microbatches` did this to a one-day-old orchestrator database. `Store._migrate` now adds missing
columns on open; add to `ADDED_COLUMNS` whenever `SCHEMA` gains one.

## Restarting a service without stopping the old one looks like it worked

`nohup ... &` on a port already bound fails in the background and leaves the *old* process
serving. The health check passes, and the symptom is code that will not take effect: a plan that
still reports the pre-change number. Kill by pid from `ss -ltnp` first. `pkill -f orchestrator.py`
is worse than useless over ssh - the remote command string contains the pattern, so it matches
its own shell and kills the restart it was about to run.
With the same `--db` it also does damage before it fails: the second process opens the store, seals
every open session as it would after a crash, and only then fails to bind, so the live orchestrator's
devices all read as not attached until their workers re-register (2026-09-29).

## node-a and node-b can never be adjacent in a pipeline

A->B is blocked outright. B->A now works on the whole 47600-47620 range rather than on 47600
alone, so **the pair has one usable direction**: node-b must dial and node-a must answer. That is
a constraint on which end listens, not on adjacency, and `_link_owners` already decides that from
measured reachability.

What has not changed is that **node-b cannot be dialled by anybody**. It is the one machine nobody
here administers, so it can only ever be the end that dials out. With three nodes that still
leaves node-c as the natural middle - it is now dialable *and* able to dial - but it is no longer
forced there by node-a being unreachable.

The planner now works this out for itself from measured links - `_order_by_link` minimises
boundaries with no measurement in either direction, ahead of anchor placement and bandwidth, and
`_link_owners` overrides the tier heuristic when nobody has been measured reaching the machine
tier chose. Both act only on positive evidence, so an unmeasured pool behaves exactly as before.

**`node-b -> node-a` can be recorded now** (#34). It was deliberately left out for a year, because
it works on 47600 only and reachability was modelled per pair - so recording it would have let the
solver place that pair at a boundary whose port the link cannot carry, and the stage would hang on
connect. Per-port reachability closes that, and the link is usable again at boundary 0.

Record it as:

```
POST /api/v1/workers/link   {"src": "node-b", "dst": "node-a", "mb_s": 20.0, "port": 47600}
POST /api/v1/workers/port   {"src": "node-b", "dst": "node-a", "port": 47601, "ok": false}
POST /api/v1/workers/port   {"src": "node-a", "dst": "node-b", "port": 47600, "ok": false}
```

**Both answers matter, and the blocked one does the work.** "Open on 47600" constrains nothing on
its own, because nobody tried 47601 and an untried port is assumed usable - that is what keeps a
pool nobody has probed planning exactly as it did. Only a recorded *block* rules a boundary out.

`POST /api/v1/workers/link` is directional and refuses a non-positive throughput, because absence
is not zero. `port` on it is optional and records that port as open.

## SIGKILL on a CUDA process can leave the card needing a reset

Done to a hung trainer on node-c, by hand, while testing recovery. Afterwards:

    nvidia-smi                      the card looks fine, memory free
    nvidia-smi -q                   Pending : GPU requires reset
    torch.cuda.device_count()       1
    torch.cuda.is_available()       False
    torch.zeros(4, device="cuda")   RuntimeError: No CUDA GPUs are available

Nothing short of `nvidia-smi --gpu-reset` or a reboot clears it, and neither is
available without root. **Ask a trainer to stop before killing it** - the supervisor's
watchdog sends SIGTERM, waits 15 s, and only then SIGKILLs, because PyTorch needs
to unwind to release the context.

Note the shape of it: the *device count* stays right while *availability* goes false. Code that
checks only `is_available()` reads this as "no GPU on this machine" rather than "the GPU on this
machine is broken", which is a much more actionable thing to say.

The card can also get there on its own. node-c took an Xid 154 mid-run on 2026-11-04: the driver
then reports `nvidia-smi --query-gpu=gpu_recovery_action --format=csv` as `Reset` (healthy reads
`None`), the trainer hangs inside CUDA, and SIGKILL does not end it, so its supervisor stays
blocked until a reboot. `nvidia-smi -r` is not supported inside a VM. The agent now reads the
recovery action itself and steps aside (`gpu-unusable`); the person's part is the reboot
(`reference/INCIDENTS.md`, 2026-11-04).

## The trainer used to fall back to CPU without saying so

`torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))`.

When node-c's card needed a reset, the stage reported `"device": "cpu"` and kept going. bfloat16
on a CPU is about 67 s a step against 1 s, so no step landed inside the orchestrator's 120 s stall
window, and the job was failed with *"every machine is answering but no stage has reported"* -
which sounds like a network fault and was a wedged GPU.

It now refuses, and says to check `nvidia-smi -q` when the device count is non-zero.
`--device cpu` still works when someone asks for it deliberately.

## A job was failed for loading its model

The stall clock is 120 s from the last *report*, and a stage loading an 8 GB model reports
nothing. On a two-stage run the first stage says `ready` and then blocks in `accept()` while the
second loads the same model - off an NTFS external drive that measured 53.7 s just to
`import torch`. That silence is longer than the stall window, so the job was failed while it was
starting up perfectly normally.

It happened twice, to runs whose stages both went on to train **to the last step**: the loss
series reached step 44 of 45 on a job the orchestrator had already marked `failed` and settled.
The symptom is confusing in two directions at once - the reason says *"every machine is answering
but no stage has reported"*, which is true and sounds like a hang, and the stage rows read
`ready, step=-1` because a later re-plan reset them while the losses, which are keyed by group
rather than by stage, kept accumulating.

A stage in `ready` that has not yet reached `connected` is *starting*, not stalled, so it is now
measured against `start_within_s` (600 s) rather than `stall_after_s` (120 s). The ordinary stall
clock resumes once every stage has connected.

**Reading the difference matters**: `losses` surviving a stage-row reset is what tells you a job
that looks like it never started actually ran to completion.

---

## Two rules that are each right and together wedge a run (2026-09-08)

Found by Sprint D's acceptance run, not by a test, and each of these cost a live run.

### A barrier nobody will arrive at never closes

**The barrier's deadline was only ever evaluated by an upload.**
The group that has not uploaded is the one that left, so after the last arrival nothing looked at
that deadline again.
And an *open outer step is precisely what forbids condemning a quiet machine* - the rule that
exists because averaging takes minutes and every heartbeat stalls through it.

So the step stayed open, which kept the departed machine from being condemned, which kept it from
being excused, which kept the step open.
Sprint D's whole excuse path was unreachable for the case it was written for.

The symptom was not a stall.
The dispatcher logged `not condemning a machine while the outer step is open` every ten seconds for
eleven minutes, and then each surviving trainer hit its own 600 s `--sync-timeout` and reported
`sync 2 never closed; the trainer will carry on with this group's own weights`.
**The run kept producing steps and had silently stopped being data-parallel** - the same failure as
`sync.enabled: true` with nothing wired, and the third time this codebase has found it.

`close_stalled_sync` fires from `download_sync`, because the stages still waiting are the ones that
want the answer and theirs is the only request arriving while nothing else happens.
Not from the dispatcher: `Dispatcher.tick` is `@guarded`, and averaging must never run under that
lock, which is why `accept_sync` is module level in the first place.

### One boundary could be closed twice

The averaging runs with no lock held, so **two callers can both pass the "this step can close" test
and both compute it**.
`accept_sync` documented that race as harmless and it was: same inputs, a pure function, one row
written either way.

**Sprint D made it expensive** by putting three non-idempotent things inside the commit: a group's
consecutive-miss count, the lease renewal that completes an outgoing span and issues a fresh one,
and the one-group-per-boundary admission.
Measured: both survivors closed outer step 2, committing **2m25s apart** because they contended for
one laptop disk.
The second close carried `drift=0.0` - it averaged the shards against the weights the first had
just written - counted one missed boundary as two, and moved both leases over forty positions
neither group had read.

The commit is a compare-and-set now, and `@guarded` is what makes it one: the check and the write
are the same lock acquisition.
**A `drift` of exactly `0.0` on a step that is not the first is the signature of a duplicate close.**

### A machine that leaves a running job is never paid

`meter` reads a stage's step count out of `job.progress.stages` and its layer range out of
`job.plan`, and `settle` runs once, at the end.
Both places a machine leaves a running job - `drop_group` and `replan_group` - delete both first.
So a departing machine is not paid zero; **it is not metered at all**, and the ledger holds no
record it was in the job.

This is `_reject`'s defect at a second site, and elastic shrink turns it from rare into ordinary,
because a departure now removes a stage instead of restarting the whole job.
`settle_departed` pays against the rows before they go.

### Two trainers on one machine race on the corpus cache

The cache key is a hash of (spec, tokeniser identity, vocab, width), so two trainers building the
same corpus agree on the file name - which is the point of the key.
They agreed on `<key>.bin.partial` too, so the first to finish renamed it out from under the
others, which died on `os.replace` naming a file they had been writing a moment earlier.
Not hypothetical: a machine running several `DSCP_HOME`s against one GPU is how this pool is
tested, and two of three stages died that way inside thirty seconds.
`.partial-<pid>`, the same answer `provision` already uses for `.staging-<pid>`.

### A shield with no duration wedges whatever it was not protecting

`_room` - the D23 check that asks whether a machine died or a room emptied - declined to act while
an outer step was open, for the measured reason every condemnation path carries: during a barrier
the orchestrator is deliberately busy and a heartbeat it was too slow to service is not evidence
anybody died.

**Both halves of that shield are permanent once the room is gone.** `sync_open` stays true while a
group that will never upload is outstanding; `_at_a_sync_boundary` reads a step count only a report
can move. And a room does not empty at a boundary - nobody waits for one to close a laptop - so the
ordinary way a room empties left `_room` declining on every tick until the stall budget ran out,
and the job was **rejected**. D23 exists to stop exactly that.

Measured on Sprint E's acceptance run: three workers stopped at step 59 with outer step 2 open, ten
minutes of `not condemning a machine while the outer step is open`, then
`every machine is answering but no stage has reported for 600s` with **`live=0` in the same log
line**, and a rejection at step 60. The checkpoint froze correctly and the contributors were paid,
so nothing was lost - the job that should have been asleep was simply finished.

Busy has a duration. `last_report_at` is the discriminator, on the dispatcher's own monotonic
clock. This is the same shape as Sprint D's barrier deadlock and the third time a rule that is
correct in isolation has wedged another rule that is also correct.

**A test can hide this.** `test_a_stage_waiting_at_the_outer_sync_is_not_a_stalled_job` asserted a
failure at t=901 while heartbeating only to t=700, so it was testing an empty pool and calling it a
dead trainer - and it passed because the shield was blocking the hibernation that should have
happened. A test whose setup contradicts its docstring will keep passing through the fix that
proves it wrong.

## The desktop app and the raw wire (2026-09-23)

### Tailwind has an `overline` utility, and the design system has an `.overline` class

Tailwind generated `text-decoration-line: overline` for every label using the design system's
`.overline` style, drawing a rule above each one, in the dashboard as much as in the app. Both
Tailwind configs now `blocklist` it. A new custom class named like a Tailwind utility needs the same.

### The desktop imports the dashboard's components, so it must not get a second React

`@dash/...` resolves into `dashboard/`, whose own `node_modules` has React. Vite's `resolve.dedupe`
for `react`, `react-dom` and `lucide-react` is what keeps one copy; without it the shared components'
hooks fail at runtime, not at build time.

### `tauri build` and `cargo test` in `desktop/` need the worker sidecar first

`bundle.externalBin` makes `tauri-build` refuse to compile without
`src-tauri/binaries/dscp-worker-<triple>`. `desktop/scripts/sidecar.sh` builds and stages it;
`verify.sh` runs it before the desktop stages.

### An infinite CSS animation costs whole percent of a core in WebKitGTK

The dashboard's breathing "live" dot, harmless in a browser tab, cost 4-5% of a core in the app's
window. The app turns it off, and `usePoll` drops identical answers so an idle window does not
re-render. Measure a new animation with the window open and idle before keeping it.

### Offscreen WebKitGTK needs compositing off

Rendering the UI in a `Gtk.OffscreenWindow` for a screenshot fails with "GDK is not able to create a
GL context" unless `WEBKIT_DISABLE_COMPOSITING_MODE=1`. That is a screenshot problem, not the app's.

### Two data-plane kinds on the wire until every stage is upgraded

Tensor frames are kind 4 (raw) since D30. A new stage decodes an old stage's kind 1, but an old stage
cannot decode kind 4 and fails on its first activation with "unknown frame kind 4". `deploy.sh`
moving the trainer with the binary is, again, what prevents it.

## Wire + Wi-Fi (2026-09-23)

### cargo run from the repo root builds somewhere else

`worker/.cargo/config.toml` sends the target directory to the data partition, and cargo finds that
file by walking up from the **current directory**, not from `--manifest-path`. So `cargo build
--manifest-path worker/Cargo.toml` from the repo root builds into `worker/target/`, and anything
that runs `$DATA/dscp/target/debug/dscp-worker` runs the previous build. It cost one harness run
reading a VRAM cap the binary had never heard of. Build from `worker/`.

### uvicorn's `::` is IPv6 only

asyncio sets `IPV6_V6ONLY` on an IPv6 server socket, so `uvicorn --host ::` refuses every IPv4
client, and `0.0.0.0` refuses the link-local address a cabled worker reaches the orchestrator by.
`scripts/ops/orchestrator.py` builds one dual-stack socket itself for either spelling and hands
uvicorn the descriptor. `daemon/main.py`, the old daemon, still binds `0.0.0.0` only.

### A boundary between two trainer versions does not connect

The data-plane handshake is mutual since D28: the listener answers the dialler's proof with its
own. A new dialler against an old listener waits 20 s for an answer that never comes, then tries
its next candidate, then gives up. `deploy.sh` moving the trainer with the binary is what keeps both
ends in step - the same rule as the frame header.

### An IPv6 link-local address is nothing without the dialler's zone

`fe80::1` is on every wire at once. The orchestrator never sends a zone, because a zone is an
interface index on the machine that owns it; the dialling supervisor adds its own, one candidate per
local wired port, and the handshake picks the right one. Python and Rust both want the **numeric**
index: Windows' friendly names do not resolve with `if_nametoindex`.

### A new `fe80::` address cannot be connected from for about a second

Duplicate address detection holds it as `tentative`. `netns_pair.py` waits for the flag to clear
before starting anything; a real cable plugged in under a running worker is covered by the dialler's
retry loop.

### A veth pair is not a cable, to the classifier

`netdev` reports a veth as Ethernet but not physical, so `netif` drops it with the Docker bridges it
usually belongs to. The harness names its veths with `DSCP_WIRED_IFACES`, which is also the answer
for a real adapter the heuristic gets wrong.

### A multi-group job with no dataset never synced

`--groups` and `--group-id` were passed to the trainer only inside the dataset block, so a job
using the smoke corpus handed `--sync-every` to a trainer that believed it was alone. Two groups
trained side by side and nothing said so. Found by `netns_pair.py --scenario sync`; both are now
always passed.

## A worktree's dashboard cannot be built through a symlinked `node_modules` (2026-11-05)

`next build` in a second worktree whose `dashboard/node_modules` is a symlink into another checkout fails with a Turbopack panic: "Symlink node_modules could not be resolved: the symlink target leaves the filesystem root".
Turbopack treats the repository as its root and refuses a link out of it.
A hard-linked copy is not a link and builds: `cp -al <checkout>/dashboard/node_modules dashboard/` (both on one filesystem, same `package-lock.json`), then remove the `.next` a failed build left, or the next build fails resolving `next/font/google` (2026-11-09).
The same works for `desktop/node_modules`.
Otherwise build the export in a checkout that has its own `node_modules` and copy `dashboard/out` over; the dashboard's sources must be the same in both (`git diff --stat <a> <b> -- dashboard/` empty).
A `desktop/node_modules` symlink in the same tree breaks the dashboard's build the same way, since Turbopack walks the whole root; add it after building.

## float16 is the slow precision on a GTX 16-series card (2026-11-09)

A GTX 1650 Ti (TU117, sm_75) has no tensor cores, and torch's float16 matmul runs there at 0.42 TFLOPS against 1.65 for bfloat16 (emulated through float32 arithmetic) and 2.7 for float32, measured on node-b with every cuBLAS setting.
"Turing has no bfloat16, so submit float16" is wrong for these cards: torch reports bfloat16 supported and it is four times faster at the same memory.
A SmolLM2-1.7B pipeline with 19 of 24 layers on node-b took 39.3 s a step in float16 and 11.0 s in bfloat16, same machines, same cable.

## The test image and the lockfile

Until 2026-12-08 the `test` stage copied no `uv.lock`, so each build resolved afresh and the suite ran FastAPI 0.165.2 while releases ran the locked 0.136.1.
It is `--frozen` now; after a lock change, `docker compose build test test-torch`.
FastAPI 0.165.2 (and perhaps earlier; 0.136.1 does not) keeps an included router whole in `app.routes` (an `_IncludedRouter`), so a test that walks `create_app().routes` for `APIRoute`s finds only the app's own: read the routers' `routes` instead, as `tests/integration/test_route_owners.py` does.

