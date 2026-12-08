# syntax=docker/dockerfile:1
#
# Two build targets:
#
#   test    — python:3.11-slim, core + dev deps only (no torch/hivemind/transformers).
#             No ML packages; no GPU required. `docker compose run --rm test`.
#
#   test-torch — the same, plus a CPU-only torch. The trainer is the one file
#             that computes gradients and it imports torch at module scope, so
#             without this it could not be tested at all: `worker/` was neither
#             copied into the image nor mounted. A separate target rather than
#             adding torch to `test` because the wheel is 175 MB against a 300 MB
#             image, and the fast loop is worth keeping fast.
#
#   runtime — python:3.11-slim, CUDA torch (pytorch-cu124 via uv.lock).
#             Requires NVIDIA Container Toolkit + `--gpus all` at runtime.
#             Used by daemon-bootstrap and daemon-peer in docker compose.

FROM python:3.11-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.5.20 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1
WORKDIR /app

# ── test ──────────────────────────────────────────────────────────────────────
# torch/hivemind/transformers/bitsandbytes are in the `gpu` optional extra.
# Test image installs only core + dev deps → no NVIDIA/CUDA packages, ~300 MB.
# DSCP_LOAD_MODEL=0 prevents any GPU code path; hivemind is mocked in tests.
FROM base AS test
# The lockfile, and --frozen, as the runtime image: without them this image
# resolved afresh at each build and tested FastAPI 0.165 while every release
# ran the locked 0.136, which a newer FastAPI's nested routers showed (W25,
# 2026-12-08).
COPY pyproject.toml README.md uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --extra dev
COPY daemon/ daemon/
COPY tests/ tests/
# The trainer lives here, and it is the one file in the project that computes
# gradients. It ran in no image and was mounted by no test script.
COPY worker/ worker/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra dev
ENV DSCP_LOAD_MODEL=0
CMD ["uv", "run", "pytest", "tests/", "-v", "--tb=short"]

# ── test-torch ────────────────────────────────────────────────────────────────
# CPU torch, from the CPU index rather than the cu124 one `tool.uv.sources`
# pins: this image has no GPU and never will, and the CUDA wheel is several
# gigabytes of driver libraries it would never load. Installed into the venv uv
# already built, outside the project's own resolution, so the lockfile and the
# runtime image are untouched by it.
FROM test AS test-torch
# numpy alongside it: `safetensors.torch.save_file` reaches for it to get at a
# tensor's bytes, and recent torch wheels no longer pull it in, so without this
# every adapter test fails on an import three frames down inside safetensors.
#
# transformers too, for the architecture harness. It builds each model_type tiny
# from `AutoConfig.for_model` and never downloads a checkpoint - the question is
# about the architecture, not about any particular weights - so this costs the
# library and nothing else. Pinned to the worker's TRANSFORMERS_VERSION
# (worker/src/main.rs): unpinned, a rebuild tested a release no worker runs
# (tests/unit/test_architectures.py checks the two agree).
#
# accelerate as well, at the worker's ACCELERATE_VERSION: the streaming loader
# builds on meta through it and falls back to `from_pretrained` without it, so
# every streamed-loader test compared `from_pretrained` with itself and passed
# (found by T8, whose MoE stages the stream could not load at all).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --index-url https://download.pytorch.org/whl/cpu torch numpy && \
    uv pip install transformers==5.8.1 accelerate==1.14.0
ENV DSCP_TORCH_TESTS=1
CMD ["uv", "run", "pytest", "tests/", "-v", "--tb=short"]

# ── runtime ───────────────────────────────────────────────────────────────────
# --frozen: exact versions from uv.lock (CUDA torch via pytorch-cu124 index).
# --extra gpu: adds bitsandbytes + accelerate for NF4 quantized inference.
# Requires NVIDIA Container Toolkit + --gpus all at runtime.
FROM base AS runtime
COPY pyproject.toml README.md uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --extra gpu
COPY daemon/ daemon/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra gpu
EXPOSE 8000 31337
ENTRYPOINT ["uv", "run", "daemon/main.py"]
