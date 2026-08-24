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
# Both point at the external drive: a CUDA-era Rust build tree plus the crate
# registry is a few hundred megabytes, and the system disk is the tight one.
export CARGO_HOME="${DSCP_HOME:-/run/media/tonibirat/TOSHIBA_EXT/dscp}/cargo-home"
mkdir -p "$CARGO_HOME"
echo "CARGO_HOME=$CARGO_HOME"
