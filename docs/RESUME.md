# Where we stopped: 2026-08-25 night

Everything is stopped and every machine is idle. Nothing of ours is running anywhere. Read
[`spikes/GOLDEN_RUN.md`](spikes/GOLDEN_RUN.md) first - it is the evidence behind all of this.

## One sentence

The full stack ran end to end on real hardware for the first time; the three-node pipeline is
wired, verified and blocked on **1.8 GB of remaining download on node-b**, and nothing else.

## Resume in four steps

**1. Finish node-b's weights.** It has 6.3 GB of Qwen3-4B's 8.06 GB. `huggingface_hub` resumes,
so this picks up where it stopped. It stalled twice on the office uplink with no timeout and the
process alive, so watch the `.incomplete` files rather than `du` on the directory.

    ssh biraj-vm-main
    HF_HOME=~/dscp/hf-cache ~/dscp/runtime/py312/bin/python3 -c "
    from huggingface_hub import snapshot_download
    snapshot_download('Qwen/Qwen3-4B', local_dir='$HOME/dscp/models/Qwen3-4B',
                      allow_patterns=['*.json','*.txt','*.safetensors'], max_workers=4)"

    # progress, from node-a:
    ssh biraj-vm-main 'find ~/dscp/models/Qwen3-4B \( -name "*.incomplete" -o -name "*.safetensors" \) \
        -printf "%s\n" | awk "{s+=\$1} END {printf \"%.2f GB / 8.06\n\", s/1e9}"'

node-b was at 8.6 GB free with our footprint down to 13 GB. The remaining download fits.

**2. Redeploy the worker binary.** The one on the machines predates today's `--steps` and
`--microbatches` change, so it will not pass them.

    cd worker && CARGO_TARGET_DIR=/run/media/tonibirat/TOSHIBA_EXT/dscp/target \
      CARGO_HOME=/run/media/tonibirat/TOSHIBA_EXT/dscp/cargo-home \
      RUSTFLAGS="-C target-feature=+crt-static" \
      cargo build --release --target x86_64-unknown-linux-gnu
    BIN=/run/media/tonibirat/TOSHIBA_EXT/dscp/target/x86_64-unknown-linux-gnu/release/dscp-worker
    cp $BIN /run/media/tonibirat/TOSHIBA_EXT/dscp/bin/dscp-worker
    scp $BIN nworks-second:~/.dscp/bin/dscp-worker
    scp $BIN biraj-vm-main:~/dscp/bin/dscp-worker

`worker/trainer.py` also changed today. Re-sync it to all three at `<home>/repo/worker/trainer.py`.
The `worker/` level matters: the trainer finds `daemon/` at its own grandparent.

**3. Bring the stack up.** Full runbook in [`reference/DEPLOYMENT.md`](reference/DEPLOYMENT.md).
Short version: orchestrator on node-c bound to `0.0.0.0`, dashboard on node-a pointed at
`http://192.168.10.233:8000`, one agent per machine with node-c as `DSCP_TIER=1`.

**4. Submit the job it was all built for.**

    {"model_name": "Qwen3-4B", "config": <config.json>, "dtype": "float32",
     "seq_len": 2048, "steps": 24, "microbatches": 4}

Expect `1G x 3P`, `node-a[0:9] + node-c[9:28] + node-b[28:36]`, node-c answering both boundaries
on 47600 and 47601. **`microbatches: 4` has never been run.** Today's rehearsal was a single
stage, where the 1F1B schedule is trivial. The first three-stage run is also the first real test
of the schedule, of the boundary protocol under overlap, and of the new streaming loader on a
middle stage on a GPU.

## What changed today

- **Streaming stage loader** (`worker/trainer.py`). Builds on meta, prunes unowned layers and the
  unused embedding/head there, streams only the survivors from mmap to device, and skips whole
  checkpoint shards it has no business reading. Verified bit-identical to the old loader:
  93 tensors, 2 buffers, worst |diff| 0.000e+00, and an identical middle-stage forward.
- **Anchors go interior** (`daemon/scheduler/topology.py`). Was placing the Tier 1 machine at an
  end, leaving a boundary between two firewalled laptops.
- **`steps` and `microbatches` belong to the job**, not to trainer defaults the supervisor never
  overrode. Every job before today ran at one micro-batch, so no pipeline ever overlapped.
- Docs: this file, `spikes/GOLDEN_RUN.md`, the reachability matrix and host-RAM ceiling in
  `reference/GOTCHAS.md`, the measured model table in `design/MODEL_SUPPORT.md`, the runbook in
  `reference/DEPLOYMENT.md`.

## Open, in the order they matter

1. **The three-node run.** Everything else is in place.
2. **The planner does not model reachability.** An unreachable pair reads as unmeasured, and
   unmeasured is treated as free by the ordering. A plan across an unreachable pair fails as a
   stage hanging on connect, which is the worst place to find out. Anchor-interior ordering
   avoids it on *this* pool by construction, not in general.
3. **The planner does not model host RAM or disk.** node-c is 12.8 GB of VRAM behind 7 GB of RAM.
   The loader no longer needs the whole model in host memory, but the constraint is still
   inexpressible, and nothing checks a peer can store the checkpoint it is about to be sent.
4. **Nothing verifies arithmetic.** D14 settles on group corroboration, which is agreement, not
   correctness. Real verification needs the same micro-batch computed twice.
5. `POST /shard` still has no callers.
6. D8's relay (headscale + DERP) is specified and unbuilt. Ops, not code.
7. The repo is private, so the one-line installer 404s. `DSCP_DIST=<dir>` is the working route.

## Housekeeping

- **node-a's ufw opens 47600 and nothing else.** If you ever want node-a to answer two boundaries
  it needs 47601 open too, which needs a sudo password nobody has scripted.
- The Speech-to-Text process that was holding 2.4 GB on node-a's GPU exited during shutdown. It
  was not targeted - only three explicit pids were killed and none was it - but check it.
- Machine footprints after cleanup: node-a 509 GB free on the external drive, node-b 8.6 GB free
  with 13 GB of ours, node-c 69 GB free with 15 GB of ours. Every trace lives under one
  `DSCP_HOME` per machine, so `scripts/ops/teardown.sh` removes all of it.
