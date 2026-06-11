# syntax=docker/dockerfile:1
#
# Two build targets:
#
#   test    — python:3.11-slim, CPU torch (PyPI), all dev deps.
#             No GPU required. Used by CI and `docker compose run --rm test`.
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
# --no-sources skips [tool.uv.sources] torch override → installs CPU torch
# from PyPI. No --frozen so CUDA hashes in uv.lock don't conflict.
FROM base AS test
COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-install-project --no-sources --extra dev
COPY daemon/ daemon/
COPY tests/ tests/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-sources --extra dev
ENV DSCP_LOAD_MODEL=0
CMD ["uv", "run", "pytest", "tests/", "-v", "--tb=short"]

# ── runtime ───────────────────────────────────────────────────────────────────
# --frozen uses committed uv.lock (CUDA torch via pytorch-cu124 index).
# PyTorch wheel bundles its own CUDA runtime; host only needs an NVIDIA driver.
FROM base AS runtime
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev
COPY daemon/ daemon/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev
EXPOSE 8000 31337
ENTRYPOINT ["uv", "run", "daemon/main.py"]
