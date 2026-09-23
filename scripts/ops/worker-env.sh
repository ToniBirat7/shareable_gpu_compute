#!/usr/bin/env bash
# Cargo environment for the Rust worker. Source it, do not run it.
#
#   source scripts/ops/worker-env.sh && cargo build --release
#
# CARGO_HOME cannot be set from .cargo/config.toml (cargo reads the config
# *from* CARGO_HOME, so it is already resolved by then), which is why this
# exists as a shell file. The target directory can be, and is set in
# worker/.cargo/config.toml.
#
# Both point at the data partition rather than the system disk: a CUDA-era Rust
# build tree plus the crate registry is a few hundred megabytes, and `/` is the
# tight one here at 95% full.
#
# They used to point at the external USB drive, which twice dropped off the bus
# mid-run and came back under a different device node - taking every open file
# handle, and with them the trainer and its supervisor. Nothing that a run or a
# build depends on lives there any more.
export CARGO_HOME="${DSCP_HOME:-/run/media/tonibirat/New Volume/dscp}/cargo-home"
mkdir -p "$CARGO_HOME"
echo "CARGO_HOME=$CARGO_HOME"
