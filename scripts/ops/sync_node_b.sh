#!/usr/bin/env bash
# Put the files a pipeline stage needs onto a peer, and nothing else.
#
# Node B is someone's personal laptop. It gets the stage runner and the two
# modules that runner imports, into a directory of its own, and no more than
# that. The repo is not cloned there: it is private, and a volunteer machine has
# no business holding the whole project to run one stage.
#
# The layout is mirrored rather than flattened because the script resolves its
# imports from its parent directory, so `scripts/` and `daemon/` must sit as
# siblings on both ends.
#
#   ./scripts/sync_node_b.sh                     # defaults below
#   ./scripts/sync_node_b.sh myhost ~/elsewhere
set -euo pipefail

HOST="${1:-biraj-vm-main}"
ROOT="${2:-dscp_run}"          # relative to the remote home directory
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

FILES=(
  worker/trainer.py
  scripts/spikes/spike6_distributed_lora.py
  daemon/__init__.py
  daemon/models/__init__.py
  daemon/models/boundary.py
  daemon/net/__init__.py
  daemon/net/wire.py
  daemon/net/channel.py
  daemon/pipeline/__init__.py
  daemon/pipeline/schedule.py
)

echo "== syncing to $HOST:~/$ROOT"
ssh -o BatchMode=yes "$HOST" "mkdir -p ~/$ROOT/scripts/spikes ~/$ROOT/worker ~/$ROOT/daemon/models ~/$ROOT/daemon/net ~/$ROOT/daemon/pipeline"
for f in "${FILES[@]}"; do
  scp -q -o BatchMode=yes "$HERE/$f" "$HOST:~/$ROOT/$f"
  echo "  $f"
done

# Import it rather than trust the copy. Spike 3 found a half-written runtime on
# a slow disk that looked complete from a directory listing and failed on
# import; a file listing is not evidence that code loads.
echo "== verifying on $HOST"
ssh -o BatchMode=yes "$HOST" "cd ~/$ROOT && ~/dscp/runtime/py312/bin/python3 -c '
import sys; sys.path.insert(0, \".\")
from daemon.net.wire import send_tensor, recv_tensor, MAX_FRAME
from daemon.net.channel import Channel
from daemon.models.boundary import boundary_kwargs, find_decoder_layers
from daemon.pipeline.schedule import stage_schedule, bubble_fraction
print(\"  imports resolve, MAX_FRAME\", MAX_FRAME)
print(\"  1F1B p=2 m=4 stage0:\", list(stage_schedule(0,2,4)), \"bubble %.0f%%\" % (bubble_fraction(2,4)*100))
'"
echo "== ready"
