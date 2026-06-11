# syntax=docker/dockerfile:1
#
# Two build targets:
#
#   test    — python:3.11-slim, core + dev deps only (no torch/hivemind/transformers).
#             No ML packages; no GPU required. Used by CI and `docker compose run --rm test`.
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
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-install-project --extra dev
COPY daemon/ daemon/
COPY tests/ tests/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --extra dev
ENV DSCP_LOAD_MODEL=0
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
