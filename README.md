# DSCP - Decentralized Shareable Compute Protocol

**Pool the idle GPUs in a university department so students can fine-tune models no single laptop can handle.**

A student with a 6 GB RTX 3060 cannot fine-tune a large model. Their department has lab
workstations sitting idle overnight and classmates with gaming laptops doing nothing at 2am.
DSCP turns that scattered compute into one pool, and gives back what it takes: contribute while
you sleep, spend the credits on your own coursework.

Open source. Built for a single institution, not the open internet, and most of the design
follows from that choice.

**Status:** design complete, implementation starting. See *Where this stands* below.

---

## How it works

Two kinds of participant:

| | **Tier 1 - Lab machines** | **Tier 2 - Student laptops** |
|---|---|---|
| Enrolled by | sysadmin | the student, opt-in |
| Runs as | headless background service | system tray app |
| Availability | always on | elastic, yields instantly |
| Guards | none needed | battery, thermal, gaming |
| Incentive | none, departmental infrastructure | earns credits |

Tier 1 is the point. A volunteer network with no members is useless, and nobody joins something
useless - which is why Petals cleared every technical bar in 2022 and its public swarm still sits
near-empty. Lab machines make the pool useful on day one, whether or not any student has installed
anything. That option only exists because we target an institution.

A job is split into **G data-parallel groups of P pipeline stages** (roughly 10 x 10 for 100
devices). Within a group, activations flow across layer boundaries. Across groups, DiLoCo-style
outer sync every ~500 steps cuts coordination traffic ~500x. Losing one laptop degrades one group
of ten, not the whole run.

---

## Where this stands

Being direct, because an earlier version of this README oversold it.

**Done:** a working Python orchestrator - 672 passing tests, 57-endpoint API, live config,
Prometheus metrics, Next.js dashboard, credit ledger. Plus a full design and research pass
(`docs/`).

**Not done:** the distributed training itself. Today the Python code runs a whole model locally or
proxies a whole job to one peer. `POST /shard`, which would execute a layer range, has zero
callers. **The Rust worker does not exist yet.** That is the next thing, and it is most of the
project.

Honest timeline to the full goal (~100 devices, one-click install), solo and part-time:
**12-18+ months.**

---

## Design decisions

Nineteen decisions are locked in [`docs/DECISIONS.md`](docs/DECISIONS.md), each recording the
alternative rejected and why. The load-bearing ones:

- **PyTorch** for training. llama.cpp cannot train - its backward pass is
  [broken on every modern architecture](https://github.com/ggml-org/llama.cpp/issues/18805).
- **Rust supervisor + embedded Python runtime.** Rust owns the network, OS integration, and
  parsing of untrusted tensors from other people's machines. Python owns only the training step.
- **LoRA/QLoRA first.** ~19 GB across ~4 devices instead of 416 GB for full fine-tuning.
- **Nvidia first**, Apple Silicon in v2.
- **Never one deep pipeline.** 100 stages is 49.7% bubble and 1.7 GB of in-flight activations per
  stage. Hybrid groups instead.
- **Phi-accrual failure detection**, not fixed timeouts - and optimise *recovery*, not detection.
- **Public training data only in v1**, plus `--tier1-only` for sensitive work. Sending activations
  to peers is architecturally split learning, where reconstruction attacks are real.

---

## Documentation

| File | Purpose |
|---|---|
| [`docs/design/REQUIREMENTS.md`](docs/design/REQUIREMENTS.md) | What we are building, for whom, on whose hardware |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | The 19 locked decisions and what each rejected |
| [`docs/design/ARCHITECTURE.md`](docs/design/ARCHITECTURE.md) | Technical specification |
| [`docs/research/RESEARCH_FINDINGS.md`](docs/research/RESEARCH_FINDINGS.md) | Engine survey, topology math, training-from-scratch bounds |
| [`docs/design/MODEL_SUPPORT.md`](docs/design/MODEL_SUPPORT.md) | Which architectures we split, and why the rest run single-node |
| [`docs/spikes/SPIKE1_RUNBOOK.md`](docs/spikes/SPIKE1_RUNBOOK.md) | Spike 1: network reality check, how to run it and read it |
| [`docs/spikes/SPIKE1_RESULTS.md`](docs/spikes/SPIKE1_RESULTS.md) | Spike 1 measured results and what they changed |
| [`docs/spikes/SPIKE2_RESULTS.md`](docs/spikes/SPIKE2_RESULTS.md) | Spike 2/2b: boundary autograd proven bit-exact |
| [`docs/spikes/SPIKE3_RESULTS.md`](docs/spikes/SPIKE3_RESULTS.md) | Spike 3: Rust supervisor + embedded PyTorch runtime |
| [`docs/spikes/SPIKE4_RESULTS.md`](docs/spikes/SPIKE4_RESULTS.md) | Spike 4: hybrid topology, DiLoCo convergence |
| [`docs/research/PRIOR_ART.md`](docs/research/PRIOR_ART.md) | What to adopt from Petals, exo, prima.cpp, DiLoCo, DeMo, rCUDA |
| [`docs/design/NETWORKING.md`](docs/design/NETWORKING.md) | QUIC vs TCP, campus AP isolation, connectivity |
| [`docs/design/DISTRIBUTION_STRATEGY.md`](docs/design/DISTRIBUTION_STRATEGY.md) | Packaging, code signing, onboarding friction |
| [`docs/research/FEASIBILITY_REALITY_CHECK.md`](docs/research/FEASIBILITY_REALITY_CHECK.md) | Memory and bandwidth math; what is physically possible |
| [`docs/reference/API.md`](docs/reference/API.md), [`docs/reference/GOTCHAS.md`](docs/reference/GOTCHAS.md) | Current orchestrator reference |

New here? Read `REQUIREMENTS.md`, then `DECISIONS.md`.

---

## Running the orchestrator

Everything runs in Docker. No local Python or Node needed.

```bash
docker compose build

# tests - the mounts are mandatory, see below
docker compose run --rm \
  -v "$(pwd)/daemon:/app/daemon:ro" \
  -v "$(pwd)/tests:/app/tests:ro" \
  test uv run pytest tests/ -q

docker compose up daemon-bootstrap   # API on :8000
docker compose up dashboard          # UI on :3000
```

**The mounts are not optional.** The Dockerfile bakes `daemon/` and `tests/` at build time, so an
unmounted run tests the last-built image and reports a false green.

---

## Known limitations

Documented rather than hidden, here and in [`docs/reference/GOTCHAS.md`](docs/reference/GOTCHAS.md):

`POST /shard` has no callers. `allocate_layers()` sorts on VRAM only and ignores latency.
`runner.py` base64-encodes tensors (33% waste) and predates the current transformers layer API.
The `gpu` extra is never installed in the test image, so the ML path has no automated coverage.
CI was removed in Aug 2026; verification is local.

---

## Research

The consolidated research wiki is in [`.wiki-shareable-gpu/`](.wiki-shareable-gpu/). The ten raw
domain wikis live only on their `research/*` branches (`git checkout research/prior-art`), not on
`master`.

That corpus predates the Aug 2026 pivot and measured **inference decode** (8 KB activations at
seq=1). Training activations are ~4,000x larger, so read it alongside
[`docs/research/FEASIBILITY_REALITY_CHECK.md`](docs/research/FEASIBILITY_REALITY_CHECK.md) §2 rather than on its own.

## Contributing

The design is settled; the worker is not written. Start with `docs/design/ARCHITECTURE.md` §9 for build
order. Phase 0 spikes (network reality check, layer-boundary backward) gate everything else and are
the most useful place to help.

## License

No `LICENSE` file yet - needs choosing before public release. Consult the repository owner.
