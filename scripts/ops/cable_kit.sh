#!/usr/bin/env bash
# Pack everything a second laptop needs for the cable test into one file, for a
# USB stick or a chat message: the repository is private, so a friend's laptop
# cannot clone it or download a release, and there is no SSH to deploy over.
#
#   ./scripts/ops/cable_kit.sh            # -> dist/dscp-cable-kit.tar.gz
#
# Inside:
#   link_check.py, CABLE_TEST.md   the cable check; any OS with Python 3.8+
#   linux/                          the full DSCP worker for the job-level test:
#     dscp-worker                   static x86_64 build of this tree
#     repo/daemon, repo/worker/trainer.py
#     install.sh                    puts them where the worker looks, no root
#
# The binary, the trainer and daemon/ come from the same tree, for the reason
# deploy.sh gives: they are one artefact in three files, and the data plane's
# frame changes with them (the !QBI gotcha in CLAUDE.md).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

TARGET="x86_64-unknown-linux-gnu"
echo "==> building the static worker"
# Static for the same reason as release.sh: this machine's glibc is newer than
# the laptop it is going to.
(cd worker && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target "$TARGET")
BIN=$(cd worker && cargo metadata --format-version 1 --no-deps \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/$TARGET/release/dscp-worker
ldd "$BIN" 2>&1 | grep -q "statically linked" || { echo "not a static binary: $BIN" >&2; exit 1; }

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
kit="$stage/dscp-cable-kit"
mkdir -p "$kit/linux/repo/worker"
cp scripts/ops/link_check.py docs/reference/CABLE_TEST.md "$kit/"
cp "$BIN" "$kit/linux/dscp-worker"
cp worker/trainer.py "$kit/linux/repo/worker/"
rsync -a --exclude '__pycache__' --exclude '*.pyc' daemon/ "$kit/linux/repo/daemon/"
cat > "$kit/linux/install.sh" <<'EOF'
#!/bin/sh
# Install the DSCP worker from this kit. No root; everything under DSCP_HOME
# (default ~/.dscp), the binary in ~/.local/bin, as scripts/install.sh does.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
home="${DSCP_HOME:-$HOME/.dscp}"
mkdir -p "$home/repo/worker" "$HOME/.local/bin"
rm -rf "$home/repo/daemon"
cp -R "$here/repo/daemon" "$home/repo/daemon"
cp "$here/repo/worker/trainer.py" "$home/repo/worker/trainer.py"
cp "$here/dscp-worker" "$HOME/.local/bin/dscp-worker"
chmod +x "$HOME/.local/bin/dscp-worker"
echo "Installed: ~/.local/bin/dscp-worker, and the trainer in $home/repo."
echo "Next (CABLE_TEST.md, level 2):"
echo "  dscp-worker doctor"
echo "  dscp-worker provision      # the Python runtime and PyTorch, several GB, once"
echo "  dscp-worker net            # should list the cable under 'cables'"
EOF
chmod +x "$kit/linux/install.sh" "$kit/linux/dscp-worker" "$kit/link_check.py"
git describe --always --dirty > "$kit/BUILT_FROM"

mkdir -p dist
tar -C "$stage" -czf dist/dscp-cable-kit.tar.gz dscp-cable-kit
echo "==> dist/dscp-cable-kit.tar.gz ($(du -h dist/dscp-cable-kit.tar.gz | cut -f1)), from $(cat "$kit/BUILT_FROM")"
echo "    Copy it to the other laptop and: tar xzf dscp-cable-kit.tar.gz"
