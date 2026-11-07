# Commands

Every command for building, testing and running DSCP, moved out of `CLAUDE.md` on 2026-10-30 (which keeps the few used every session).

## The Python orchestrator, the worker and the desktop app

- **Everything: `./scripts/ops/verify.sh`** (ruff, mypy, both test images, cargo, tsc, `audit.sh`; `--fast` skips
  the torch image, the dashboard and the two container stages, `wiped` and `image`). A new route needs a row in `tests/integration/test_route_owners.py`. `.github/workflows/ci.yml` runs most of `--fast` on pull requests only (2026-10-15); a push to master runs nothing.
- Tests: `./scripts/ops/test.sh` (wraps the compose run with every mount the suite needs).
  `--torch` swaps in an image with a CPU torch - without it the 25 trainer tests all skip.
- Lint / types: `./scripts/ops/test.sh uv run ruff check daemon/ tests/ scripts/` / `... uv run mypy daemon/`
- The pages in Chromium, from a demo pool (four machines, a run 900 steps in, a served model): `cd dashboard && DSCP_EXPORT=1 npx next build`, then `uv run --extra dev pytest tests/integration/test_pages.py -q` on the host (the test image has no browser, so they skip there).
  `uv run --extra dev python tests/integration/test_pages.py` holds the same pool open to look at; a dashboard defect is red here first.
- Run: `docker compose up daemon-bootstrap` (8000), `dashboard` (3000)
- Serve a model in OpenAI's shape: a job with `mode=generate`, `serve=true`, `batch` = conversations at once; clients use `/v1` with a `coordinator key add <name>` key (`docs/reference/API.md`).
- Orchestrator only (no GPU, no hivemind): `uv run scripts/ops/orchestrator.py --db data/orchestrator.db`
- Coordinator from the binary (D36): `dscp-worker coordinator` (port 47615; `invite`, `key`, `refuse`, `admit`, `link`, `secrets`, `backup`, `snapshot`, `takeover` = a standby in the pool's place, `reclaim` = the maker takes it back, D37; `upgrade` = signed release in, unit restarted, no drain), `service install --coordinator`;
  a machine joins with `dscp-worker join <link>` (writes `$DSCP_HOME/pool.json`, no secret), then `agent` or `service install`.
  `dscp-worker discover --json` says which pool the network leads to (name, four words, id) and sends nothing; `join <code> --pool <id>` is the yes given without a terminal, as the desktop app does (S4).
  E2E for both `./tests/integration/test_coordinator.sh`; finding a pool with no address, `test_join_dns.sh` (DNS) and `test_join_cable.sh` (a cable and mDNS, two namespaces, no root). The dashboard's static export it carries: `cd dashboard && DSCP_EXPORT=1 npx next build`.
- Runtime locks (S14): `uv run scripts/ops/lock_runtime.py` after moving any pin in `worker/src/main.rs` (`TORCH_VERSION` and its neighbours) or `PINS` in `worker/src/coordinator.rs`; it rewrites `worker/locks/`, which the binary embeds and installs with `pip --require-hashes`.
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
- The pilot (`docs/design/PILOT.md`): each night `bash scripts/ops/pilot_night.sh evening`, each morning `... morning`, from node-a by hand (both pilot workers stop and start, a line each in node-c's intervention log); the verdict `scripts/ops/pilot_verdict.py`, the snapshots `pilot_snapshot.py`.

## Testing without a second machine

- E2E without a second machine: `uv run scripts/ops/netns_pair.py --scenario pipeline|sync|reach|eval` (`reach` = a real firewall, `eval` = post-training evaluation); a shaped gigabit
  switch `netns_switch.py [--train|--drill]`; the pilot's week in 25 minutes `netns_pilot.py` (run it after any
  scheduler, barrier or credit change; `--takeover` after any change to D37's election, follow or copy).
- Faults, one at a time: `uv run scripts/ops/netns_chaos.py --scenario 1..8|all` (stop budget, full disk, a tenant on the card, flapping link, coordinator
  killed and reclaimed, a file damaged at rest, clock skew, a group lost mid-span). It runs `DSCP_WORKER`, or the checkout's debug build.
- A slow uplink, binary against binary: `uv run scripts/ops/netns_uplink.py --binary master=PATH --binary branch=PATH [--steps 100] [--repeat 2]` runs the pilot's job with node-a behind 5 Mbit/s and 130 ms (Tailscale's relay) and prints node-a's barrier wait beyond the floor per run. GPU: a night window only.
