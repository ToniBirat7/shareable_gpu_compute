# Where we stopped: 2026-09-28

Read [`DECISIONS.md`](DECISIONS.md) for what is settled and why.
Read [`ROADMAP.md`](ROADMAP.md) for what is left.
Read [`reference/GOTCHAS.md`](reference/GOTCHAS.md) before touching the pool.

## One paragraph

v2.0's first seven sprints are built, and five of them are accepted on real hardware.
A job can now sleep through an empty pool, grow and shrink while it runs, and resume from a checkpoint taken at a different topology.
Each machine holds its own key, and the dashboard has a participant portal.
v0.8.0 of the worker is released and signed (2026-09-23), with the Linux desktop app's `.deb` on the same release under the same signature.

**Since 2026-09-23 the direction is wire + Wi-Fi** (D28, `design/HYBRID_NETWORK.md`): the cable carries what is heavy, Wi-Fi carries everything else, and nobody configures an address.
Sprint J is built and accepted in software on two namespaced machines with a link-local-only cable: pre-training, LoRA fine-tuning and inference each run across the cable, fall back to Wi-Fi when it is pulled, and the outer sync crosses it to an orchestrator on the cabled machine.
The outer step's arithmetic left interpreted Python (D29): 107.9 s to 9.2 s at 362M and two groups, bit-identical.
What it has not had is **two real laptops and a real cable** - that is O11, and it is the next thing to do when the hardware is at hand.

**Also 2026-09-23, Sprint K** (D30, D31): tensors cross the wire as raw bytes (4 MB encodes in 42 us, not 2153 us; the channel went from about 1 to 1.35-2.0 GB/s; harness losses bit-identical), and every faster protocol was measured or argued out - Python is under 1% of a generated token.
The **desktop app** exists (`desktop/`, `design/DESKTOP_APP.md`): a Tauri tray and window over the worker, built from the dashboard's own components, shipping the static worker beside it, pausing through the guard, pairing a browser in one click, 40 MB in the tray.
Linux only so far; Windows and macOS are O13.

**2026-09-24**: O11 level 1 passed on two real laptops (0.11 ms and 58 MB/s over the cable, against 3.2 ms and 6-14 MB/s on Wi-Fi), and D32 made int8 training boundaries available (half the bytes, inside the noise floor at 3 and 6 stages; opt-in until O14). Details below and in `research/WIRED_LINKS.md` §10-11.

**2026-09-28, node-a and node-c (node-b unavailable):** O1 answered (outer momentum hurts: 6.517 / 6.557 / 6.608 at mu 0 / 0.5 / 0.9, so `mu = 0` stays and Sprint H is unblocked); O14's LoRA half answered after finding that per-token int8 cost a pretrained model +0.028 (the codec now scales per 32 values, and LoRA on SmolLM2-1.7B at nf4 is inside its noise floor); and a loss-spike rollback now restores the checkpoint it chose, which it never did (stages keep their previous checkpoint; `reference/INCIDENTS.md`).
**Later 2026-09-28, Sprint H (D33):** a group that misses an outer step is folded into the next close at `w(s)/G`, refused past 4 steps or when it points against where the others went, and the trainer keeps Adam's moments unless re-seeded.
A first version from another agent applied the delta on arrival and was rewritten after four defects reproduced (`reference/INCIDENTS.md`).
**O4 answered the same day:** keeping Adam's moments across a sync beat resetting them, 6.313 against 6.538 held-out, twelve times the noise floor.
**And D34, int8 outer syncs:** `sync_codec: "int8"` halves both directions of every outer sync (143 MB against 269 MB at 135M); the weights, not deltas, measured inside the noise floor (6.319 against 6.313).
**And the first two-machine split on node-a and node-c** (orchestrator on node-c:8010, because node-a's firewall admits 47600 but not 8010): Qwen3-4B QLoRA at nf4 with int8 boundaries, node-c layers 0-26 and node-a 26-36 plus the head, 30 steps at 5.0 s/step over the LAN with no restarts; and generation of the same model at bf16, which node-a cannot hold alone, split 0-29 / 29-36 at 35-36 tokens/s with coherent text. Setting it up found the planner refusing a 14B the pool could hold (`reference/INCIDENTS.md`), fixed.
**And Sprint H accepted:** one group stopped for two outer steps, merged at `s = 2`, held-out 6.303 against 6.313 with nobody late. Setting it up found that a group that fell behind stayed behind in its labels, fixed in the same change.
**Deploy is pending the user**: node-a and node-c run 7f95c75; 303d4cb (streaming nf4 stages, RoPE buffers) changed the trainer. `./scripts/ops/deploy.sh node-a node-c` updates both, and the 7B run below needs it on node-c.

**State at close of 2026-09-28**: everything committed and pushed (last code commit 303d4cb), no DSCP process on either machine, both GPUs free, run scratch and the debug tree removed.
Kept on purpose for the 7B run: Qwen2.5-7B on node-c (`~/.dscp/models/Qwen2.5-7B`, all four shards, 15 GB) and on node-a (`$DATA/dscp/models/Qwen2.5-7B`, shards 3-4 only, 7 GB: layers 14-27 and the head), and its FineWeb corpus (`008780a52dccc34748253396b4c4ed28.bin`, 8.7 MB, 4239 windows at 513) in both machines' `datasets/corpora`. Free: node-a 12 GB, node-c 16 GB.
**`dist/dscp-cable-kit.tar.gz` is stale** (the trainer and `daemon/` changed since D32): run `./scripts/ops/cable_kit.sh` again before handing it to the second laptop.

## Done, and how each was accepted

| Sprint | What it delivers | Accepted |
|---|---|---|
| A | A job may hibernate through an empty pool instead of failing, and a dying job pays its contributors | on node-a, 2026-09-07 |
| B | A worker says goodbye on shutdown; sessions and a measured duty cycle | SIGTERM to empty pool in 2 s, against ~150 s for the detector |
| C | A new group joins a running job at an outer-sync boundary | on node-a, 2026-09-08 |
| D | A departing machine excuses its group instead of restarting the job | on node-a, 2026-09-08, G went 3 to 2 with no restart |
| E | Checkpoints are complete (optimiser, RNG, manifest) and outlive their topology | `G=3, P=1` checkpoint resumed as `G=2, P=2` |
| F | Ed25519 device identity, pairing codes, live events over SSE | built and tested; **not accepted on hardware** |
| G | The participant portal: `/join`, `/me`, a device's own history | built; contrast measured; keyboard walk-through not done |

O2 is answered: an outer step at 362M and two groups costs 107.9 s, of which 97% is the averaging loop and 2.9% is bytes.

## Next, in order

The plan for the next session:

1. **Deploy** (`./scripts/ops/deploy.sh node-a node-c`), so the installed pool runs today's last change.
2. **Finish the 7B split** (was running when the session stopped; no step measured yet). Proven at 4B; 303d4cb made nf4 stream, so node-a needs only its shards. Procedure:
   - Orchestrator on **node-c:8010** (node-a's firewall admits 47600 but not 8010; port 8000 is another project on both machines): after the deploy, `cd ~/.dscp/repo && ~/.local/bin/uv run scripts/ops/orchestrator.py --host 0.0.0.0 --port 8010 --db ~/demo.db`, or a scratch copy of the repo if the installed one lacks `pyproject.toml`.
   - Workers: node-c `DSCP_HOME=~/.dscp DSCP_NODE_ID=node-c DSCP_ORCHESTRATOR=http://192.168.10.233:8010 DSCP_TIER=1` (its LAN address, not 127.0.0.1); node-a from `$DATA/o1-a` with `DSCP_ORCHESTRATOR=http://192.168.10.233:8010 DSCP_GUARD_GPU=0 DSCP_GUARD_TEMP_C=89`.
   - Job: `Qwen2.5-7B`, `dtype nf4`, `seq_len 512`, `steps 40`, `mode lora`, `recompute block`, `loss_chunk 128`, `boundary_codec int8`, `eval_every 10`, the FineWeb spec with `max_documents 2000, holdout 0.1`. Planned node-c 0-25 / node-a 25-28 (or 0-20 / 20-28 on other free-VRAM readings; both are covered by the shards).
   - node-c's runtime has no `datasets` package, so it cannot build a corpus from Hugging Face; the one above is already cached there. A new dataset spec means building on node-a (`daemon.data.prepare.prepare`) and copying the `.bin`: the key is machine-independent.
   - Then generation at nf4 (plans node-c 0-23 / node-a 23-28; bf16 does not fit the pool). Cancel with `DELETE /api/v1/jobs/{id}`; stop workers with SIGTERM, never `pkill -f` over ssh (it matches its own command line).
   - 14B after that needs about 23 GB more on node-c: ask first.
3. **Accept Sprints F and G on hardware**, and walk the portal with a keyboard in a real browser.
4. **O5's three perturbations** - reboot, dock change, driver update on node-a - which need someone at the machine.
5. **Sprint I**: per-group `sync_every` from measured speed.

**In parallel, as soon as a second laptop and a cable are in hand: O11 on hardware** ([`design/HYBRID_NETWORK.md`](design/HYBRID_NETWORK.md), [`research/WIRED_LINKS.md`](research/WIRED_LINKS.md)).
**[`reference/CABLE_TEST.md`](reference/CABLE_TEST.md) is the procedure**, in three levels: `link_check.py` (any OS, Python only: does the cable carry DSCP's frames intact, and how does it compare with Wi-Fi), then both workers finding the cable, then `cable_compare.py` (the same jobs over the cable and over Wi-Fi).
`./scripts/ops/cable_kit.sh` packs everything the second laptop needs into one file, because the repository is private and there is no SSH.
The tools were accepted on 2026-09-24 in `netns_pair.py --scenario compare`.
**Level 1 then passed on real hardware the same day** (node-a and a student's laptop: 0.11 ms and 58 MB/s each way over the cable, against 3.2 ms and 6-14 MB/s on Wi-Fi, 585 MB intact; O11 has the caveats).
Next time, in order (and add `cable_compare.py --int8` to level 3: O14's last half, the step time that makes int8 the default): the second laptop frees 15 GB (or sets `DSCP_HOME` on a larger disk); both join the *same* Wi-Fi network name; rebuild and hand over the kit (`link_check.py` changed); level 1 again for one run with both paths, plus `ethtool` and iperf3; then levels 2 and 3.
Between test days nothing is left listening or allowed through the firewall; `CABLE_TEST.md`, *Security, and between test days*, is the checklist.
What better hardware would open is `research/WIRED_LINKS.md` §10: a gigabit switch next (a direct cable joins two machines; D21's workloads need 3-5 stages), not a faster cable; faster links only for the outer step, which then needs a ring (ROADMAP).
node-c is a VM, so wiring it needs whoever runs its host; node-b's owner has to configure its interface.

**Later on 2026-09-24, with no second machine: D32.** The question was whether a custom transfer protocol would help; D30 already says no, and `research/WIRED_LINKS.md` §11 ranks what would.
The top lever was the number of bytes per boundary, so a job may now ask for `boundary_codec: "int8"`: half of bf16's bytes, measured inside the noise floor at 3 and 6 stages (`scripts/ops/bench_boundary.py`), and half the bytes end to end in `netns_pair.py`.
It is opt-in until O14 (a LoRA A/B, then a timed two-laptop Wi-Fi run). Same day: pre-training jobs serve their `config.json` beside the weights (loads with `from_pretrained`), and a resumed run stops at its step target.
**On the next hardware day, add to the list above:** one two-stage pre-train over Wi-Fi with `boundary_codec` `none` and then `int8`, comparing s/step (O14).

**Then: Windows and macOS (O13)**, worker and desktop app together. The networking code is portable and the app's installers are configured (NSIS with the firewall rule, a macOS bundle with the Local Network string); neither system has had a build. The agent also needs a graceful stop on Windows, where there is no SIGTERM.

**When on campus Wi-Fi with two laptops: O12**, whether the access point honours the AF41 mark on inference links; if not, the mark goes (D30).

**To re-check wire + Wi-Fi without a second machine**: `uv run scripts/ops/netns_pair.py --scenario pipeline` (seven checks, about seven minutes on node-a's GPU) and `--scenario sync` (four checks). Build the worker from `worker/` first.

Measured and unfixed, and worth doing whenever they block something:

- **The planner over-estimates a full-weight stage by about 60%**, so at 360M batch 3 plans two groups and batch 4 plans one pipeline, and nothing says why.
- **The orchestrator answers nothing else for the length of an outer step**, now 9.2 s at 362M and two groups (was 108 s before D29), and every trainer waits for it.
  What is left is reading float32 shards off disk.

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
