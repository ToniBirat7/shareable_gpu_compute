# DSCP — Decentralized Shareable Compute Protocol

**Status:** research prototype, mid-pivot. Aug 2026.

Pool idle consumer GPUs on a campus network so a group can run models no single member's
machine can hold.

A student with a 6 GB RTX 3060 cannot run a 26B model. Their classmates have idle GPUs on the
same network. DSCP is an attempt to make that pooled VRAM usable, treating Nvidia laptops and
Apple Silicon Macs as equal peers.

## Where this actually stands

Being direct, because the previous version of this README oversold it:

- The Python orchestrator is real and well-tested: 672 tests, a 57-endpoint API, live config,
  Prometheus metrics, a Next.js dashboard, a credits ledger.
- **The distributed part is not built.** Today it runs a whole model locally or proxies a whole
  job to one peer. `POST /shard`, the endpoint that would execute a layer range, has zero callers.
- The native worker client that students would install does not exist yet. It is the next thing.

## Direction

Aug 2026 pivot, after a research pass documented in `docs/`:

| Layer | Language | Status |
|---|---|---|
| Worker, on student devices | Rust, vendoring llama.cpp/GGML | Not started |
| Orchestrator, scheduler, ledger, dashboard | Python (`daemon/`) | Working |
| Inference kernels | llama.cpp | Adopt, don't write |

Inference first. Distributed QLoRA fine-tuning is a later, separate decision.

**Read `docs/ARCHITECTURE.md` before contributing.** It explains why Rust over C++ and Go, why
the NVIDIA driver cannot be auto-installed, why the UI is served from the binary, and what the
whole thing realistically costs (4-6 months to a campus pilot, solo).

## Documentation

| File | Purpose |
|---|---|
| `docs/ARCHITECTURE.md` | The plan. Language, runtime, UI, complexity. |
| `docs/FEASIBILITY_REALITY_CHECK.md` | What is physically possible. Memory and bandwidth math. |
| `docs/PRIOR_ART.md` | Lessons from Petals, exo, prima.cpp, DiLoCo, DeMo, rCUDA. |
| `docs/NETWORKING.md` | QUIC vs TCP, campus AP isolation, connectivity. |
| `docs/DISTRIBUTION_STRATEGY.md` | Packaging, code signing, onboarding friction. |
| `docs/API.md` | Current orchestrator endpoint reference. |
| `docs/GOTCHAS.md` | Things that will bite you in `daemon/`. |
| `docs/PROJECT_HISTORY.md` | Delivery log for the Python phase (historical). |

## Running the orchestrator

Everything runs in Docker; no local Python or Node needed.

```bash
docker compose build

# tests — the mounts are mandatory, see below
docker compose run --rm \
  -v "$(pwd)/daemon:/app/daemon:ro" \
  -v "$(pwd)/tests:/app/tests:ro" \
  test uv run pytest tests/ -q

docker compose up daemon-bootstrap   # API on :8000
docker compose up dashboard          # UI on :3000
```

**The mounts are not optional.** The Dockerfile bakes `daemon/` and `tests/` at build time, so an
unmounted run tests the last-built image and reports a false green.

Two-node (needs 2 GPUs and NVIDIA Container Toolkit):

```bash
docker compose up -d daemon-bootstrap
./scripts/bootstrap-maddr.sh    # writes the /p2p/<PeerID> multiaddr into .env
docker compose up daemon-peer
```

## Known limitations

`POST /shard` has no callers. `allocate_layers()` ignores latency. `runner.py` base64-encodes
tensors and predates the current transformers layer API. The `gpu` extra is never installed in
the test image, so the ML path has no automated coverage. CI was removed in Aug 2026; verification
is local. These are documented rather than hidden, in `CLAUDE.md` and `docs/GOTCHAS.md`.

## Research

Ten research domains live on `research/*` branches with wikis in `.wiki-branch-<domain>/`,
consolidated into `.wiki-shareable-gpu/`. Note that this corpus predates the Aug 2026 pivot and
measured the **inference decode** case (8 KB activations at seq=1). See
`docs/FEASIBILITY_REALITY_CHECK.md` section 2 for why training is ~4,000x different.

## License

No `LICENSE` file yet. Consult the repository owner.
