#!/usr/bin/env bash
# Provision one machine to take part in a DSCP run, on its GPU.
#
# Peers exchange raw activation and gradient tensors, and D14 asks whether two
# machines agree to a tolerance. That question is only meaningful if both are
# running the same kernels, so every version here is pinned rather than
# resolved. A peer on a different torch build is a different experiment.
#
# Safe to re-run: every step checks before it acts.
#
#   ./scripts/bootstrap_gpu_node.sh
#   DSCP_HOME=/mnt/big/dscp ./scripts/bootstrap_gpu_node.sh
#
# ── superseded for the runtime half, as of #28 ───────────────────────────────
#
# `dscp-worker provision` now builds the runtime itself, into a staging
# directory it moves into place only once it works. Prefer it: this script
# installs into the live directory, so a network drop part-way through leaves a
# runtime that imports some of what it needs.
#
# Kept because it is the only thing that fetches SmolLM2-135M as plain files for
# a closed network, and because a machine with no binary on it yet has to start
# somewhere. The version pins below are duplicated from the consts in
# `worker/src/main.rs` and nothing checks that they agree - if they drift, this
# script produces a runtime `provision` will immediately rebuild, which is
# wasteful rather than wrong.
set -euo pipefail

DSCP_HOME="${DSCP_HOME:-$HOME/dscp}"
TORCH_VERSION="2.13.0"
TRANSFORMERS_VERSION="5.8.1"
MODEL_REPO="HuggingFaceTB/SmolLM2-135M"
MODEL_DIR="$DSCP_HOME/models/SmolLM2-135M"
VENV="$DSCP_HOME/runtime/py312"
PY="$VENV/bin/python3"

say() { printf '\n== %s\n' "$*"; }

# ── 1. driver, and therefore which wheel ─────────────────────────────────
say "GPU"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "  no nvidia-smi. This node can still contribute on CPU, but that is not"
  echo "  what this script is for. Install the NVIDIA driver first."
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
DRIVER_MAJOR=${DRIVER%%.*}
if [ "$DRIVER_MAJOR" -lt 525 ]; then
  echo "  driver $DRIVER is older than 525; CUDA 12.x wheels will not load. Update it."
  exit 1
fi
# Which wheel, decided by the **card** rather than by the driver.
#
# CUDA 12.x has minor-version compatibility, so one cu126 build covers every
# driver from 525 up, and keeping the pool on one build is worth more than
# matching each machine's exact CUDA version. That holds right up until a card
# appears whose kernels are not in that build at all.
#
# cu126 has no sm_120, so on Blackwell it installs cleanly, reports CUDA
# available, and dies at the first matmul with "no kernel image is available
# for execution on the device" - minutes into a job and a long way from here.
#
# cu129 rather than cu128, which is the first build with sm_120: cu128 stops at
# torch 2.11.0 while cu126 and cu129 both reach 2.13.0. The version pin above is
# the thing that makes D14's tolerance question answerable, so the CUDA build
# follows the hardware and the torch version does not.
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
CC_MAJOR=${CC%%.*}
if [ "$CC_MAJOR" -ge 10 ]; then
  INDEX="https://download.pytorch.org/whl/cu129"
  echo "  driver $DRIVER, sm_${CC/./} -> $INDEX (Blackwell or newer)"
else
  INDEX="https://download.pytorch.org/whl/cu126"
  echo "  driver $DRIVER, sm_${CC/./} -> $INDEX"
fi

# ── 2. an interpreter we own ─────────────────────────────────────────────
say "Runtime at $VENV"
mkdir -p "$DSCP_HOME"/{models,pip-cache,tmp}

# pip unpacks each wheel before installing it and the CUDA set is several GB.
# On most Linux desktops /tmp is tmpfs, so leaving TMPDIR alone spends that in
# RAM and can trip an OOM killer part-way through.
export TMPDIR="$DSCP_HOME/tmp"
export PIP_CACHE_DIR="$DSCP_HOME/pip-cache"

if [ ! -x "$PY" ]; then
  # Not just "python3". A machine's default can be newer than the torch wheels:
  # this was found on an Arch box whose python3 is 3.14 while the pool runs
  # 3.12. Preference order is closest-to-the-pool first, then descending.
  # CPython versions do not have to match across nodes; the torch version does,
  # because that is what fixes the CUDA kernels.
  BASE_PY=""
  for cand in python3.12 python3.13 python3.11 python3.10 python3.14 python3; do
    if command -v "$cand" >/dev/null 2>&1; then BASE_PY=$(command -v "$cand"); break; fi
  done
  if [ -z "$BASE_PY" ]; then
    echo "  no python3 found at all"
    exit 1
  fi
  echo "  creating from $BASE_PY ($("$BASE_PY" --version 2>&1))"
  if ! "$BASE_PY" -m venv "$VENV" 2>/dev/null; then
    echo "  venv creation failed. This is the Spike 3 filesystem case: venv needs"
    echo "  symlinks and NTFS/exFAT do not have them. Put DSCP_HOME on a native"
    echo "  filesystem, or copy a relocatable interpreter in with 'cp -rL'."
    exit 1
  fi
  # A standalone interpreter ships EXTERNALLY-MANAGED (PEP 668). Correct for a
  # system Python, wrong for a private runtime no package manager touches.
  find "$VENV" -name EXTERNALLY-MANAGED -delete 2>/dev/null || true
else
  echo "  present: $("$PY" --version)"
fi

# ── 3. pinned torch, then everything else ────────────────────────────────
say "torch $TORCH_VERSION+cu126"
if "$PY" -c "import torch;assert torch.__version__.startswith('$TORCH_VERSION');assert torch.cuda.is_available()" 2>/dev/null; then
  echo "  already installed and sees the GPU"
else
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --no-input "torch==${TORCH_VERSION}+cu126" --index-url "$INDEX"
fi

say "transformers $TRANSFORMERS_VERSION"
if "$PY" -c "import transformers;assert transformers.__version__=='$TRANSFORMERS_VERSION'" 2>/dev/null; then
  echo "  already installed"
else
  "$PY" -m pip install --no-input "transformers==$TRANSFORMERS_VERSION" "safetensors>=0.4.3"
fi

# QLoRA (D2) is the whole reason an 8B model fits on a 6 GB laptop, and `nf4` is
# the precision a job is submitted with unless someone changes it. Leaving this
# out meant every job at the default precision planned, got assigned, loaded a
# model for a cold minute, and died on an import.
say "bitsandbytes + accelerate"
if "$PY" -c "import bitsandbytes,accelerate" 2>/dev/null; then
  echo "  present"
else
  "$PY" -m pip install --no-input bitsandbytes accelerate
fi

# ── 4. the model, as plain files ─────────────────────────────────────────
# Not the HF cache: a closed campus network has no huggingface.co, so the
# weights have to be a directory that can be copied between machines.
say "Model $MODEL_REPO"
mkdir -p "$MODEL_DIR"
for f in config.json generation_config.json model.safetensors \
         tokenizer.json tokenizer_config.json special_tokens_map.json; do
  if [ -s "$MODEL_DIR/$f" ]; then
    echo "  have $f"
    continue
  fi
  echo "  fetching $f"
  code=$(curl -sL --max-time 900 -w '%{http_code}' -o "$MODEL_DIR/$f" \
         "https://huggingface.co/$MODEL_REPO/resolve/main/$f")
  if [ "$code" != "200" ]; then
    rm -f "$MODEL_DIR/$f"
    echo "  HTTP $code for $f"
    exit 1
  fi
done

# ── 5. prove it, rather than assume it ───────────────────────────────────
# Spike 3 found a half-written runtime on a slow disk that looked complete and
# failed on import. Directory listings are not evidence.
say "Self-check"
"$PY" - <<'PYEOF'
import torch, transformers
print(f"  torch          {torch.__version__}")
print(f"  transformers   {transformers.__version__}")
assert torch.cuda.is_available(), "torch cannot see the GPU"
free, total = torch.cuda.mem_get_info()
print(f"  gpu            {torch.cuda.get_device_name(0)} "
      f"sm{''.join(map(str, torch.cuda.get_device_capability(0)))}")
print(f"  vram           {free/1e9:.2f} GB free of {total/1e9:.2f} GB")
x = torch.randn(512, 512, device="cuda")
assert torch.allclose(x @ torch.eye(512, device="cuda"), x, atol=1e-5)
print("  matmul on GPU  ok")
PYEOF

say "Ready"
echo "  runtime : $PY"
echo "  model   : $MODEL_DIR"
