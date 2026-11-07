# DSCP - Decentralized Shareable Compute Protocol

**Pool the idle GPUs in a university department so students can fine-tune models no single laptop can handle.**

A student with a 6 GB RTX 3060 cannot fine-tune a large model. Their department has lab
workstations sitting idle overnight and classmates with gaming laptops doing nothing at 2am.
DSCP turns that scattered compute into one pool, and gives back what it takes: contribute while
you sleep, spend the credits on your own coursework.

Open source. Built for a single institution, not the open internet, and most of the design
follows from that choice.

**Status:** training runs, across real machines. See *Where this stands* below for what does not.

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

Being direct, because an earlier version of this README oversold it and a later one undersold it.

**It trains, distributed, on real hardware.** Qwen3-4B split across three GPUs on an office
network - an RTX 5070 and two RTX 3060 laptops - as one group of three pipeline stages with four
micro-batches:

| | node-a (3060) | node-c (5070) | node-b (3060) |
|---|---|---|---|
| layers | [0:9], embedding | [9:27], middle | [27:36], head |
| peak VRAM | 4441 MB | 6171 MB | 4175 MB |
| per step | 5390 ms | 5362 ms | 5315 ms |
| across the wire | 251.7 MB each way | 503.3 MB each way | 251.7 MB each way |

Loss 1.000471 to 0.039341 over 24 steps, and the stages then upload 36, 72 and 36 LoRA tensors
which the orchestrator merges into one PEFT-loadable adapter covering all 36 layers. The middle
stage moved exactly twice the bytes of either end, because it has two boundaries and they have
one, and the credits settled 1:1:2 against a 9:9:18 layer split. Write-up in
[`docs/spikes/GOLDEN_RUN.md`](docs/spikes/GOLDEN_RUN.md).

**It pre-trains from scratch, too (D21).**
SmolLM2-360M from random initialisation on 127M tokens of FineWeb-Edu, as two data-parallel groups on two machines with DiLoCo outer sync, finished with `restarts: 0` and held-out losses of 5.9159 and 5.9203 - within 0.0044 of each other across disjoint slices of the corpus.

**Built:**

- **The worker**: a signed, static Rust binary (`coordinator`, `join`, `follow`, `agent`, `service`, `storage`, `status`, `pause`, `resume`, `doctor`, `provision`, `upgrade`) supervising an embedded Python trainer.
  It also carries the orchestrator and the dashboard, so a pool starts from that one file.
  Each release has an Ed25519-signed checksum file that both the installer and `upgrade` verify, and carries the Linux desktop app, listed in that signed file.
  A machine turned away for running another version replaces itself from its pool's.
- **Both D21 workloads**: LoRA over a frozen base, and full-weight pre-training from random init with `adamw8bit`, block recompute (gradient checkpointing), a warmup-stable-decay schedule, loss-spike rollback, and resumable optimiser and RNG state.
- **The orchestrator**: admission and G x P planning, DiLoCo outer sync streamed to disk so the coordinator never holds a whole model, corpus leases so a group's data does not depend on how many groups exist, and phi-accrual failure detection.
- **Elastic membership**: a group can join a running job at an outer-sync boundary, a late group within the staleness bound is merged with damping at the next close (D33), a departing machine excuses its group instead of restarting the job, and an emptied pool hibernates the job rather than failing it.
- **Checkpoints that outlive their topology**: a run checkpointed as three groups of one stage resumes as two groups of two stages.
- **Device identity**: each machine holds its own Ed25519 key and proves it, with pairing codes for a student's browser.
- **A dashboard**: the operator console, and a participant portal (`/join`, `/me`) with measured colour contrast.
- **Over 2,100 Python tests and 173 Rust tests**, with end-to-end harnesses for the coordinator, a takeover, a wiped machine and a firewalled network, all run locally by `./scripts/ops/verify.sh`.

**Not done, and worth knowing before you rely on it:**

- **The outer step holds the orchestrator.** Averaging two groups at 362M takes 9.2 s (D29; it was 108 s in an interpreted loop), and the orchestrator answers nothing else meanwhile.
- **The largest from-scratch run is 362M.** D21's 1-2B target has not been attempted.
- **A pool started with `dscp coordinator` is never open**: it makes its own enrolment secret and operator token.
  The orchestrator run from a checkout is still open by default; set an enrolment secret and an operator token, or bind it to loopback.
  Device identity has not yet been accepted on hardware.
- **NVIDIA cards only, and trained on Linux alone so far** (D40).
  Windows (x86_64 and Arm) and macOS have release binaries, installers and start-at-login, built and run on CI runners, which have no NVIDIA card; no Windows laptop has yet trained with the pool.
  A Mac never lends a GPU: it holds a pool, runs the app and chats.
  The desktop app builds and passes its tests on Windows and macOS; its installers for them are unbuilt.
- **The planner over-estimates a full-weight stage's memory by about 60%**, so it sometimes plans a deeper pipeline than the pool needs.

Honest timeline to the full goal (~100 devices, one-click install), solo and part-time:
**12-18+ months.**

---

## Licence

Apache 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

Chosen because it is what the surrounding ecosystem uses - PyTorch, vLLM, HuggingFace, Petals,
Ollama - and because its explicit patent grant is what lets a university department adopt
something without asking its legal office first.

**The source is private today; the releases are public.** The signed binaries, the desktop
package and the installer are published at [ToniBirat7/dscp](https://github.com/ToniBirat7/dscp)
(the owner, 2026-11-07), so the one-line installer works for anyone. A closed network installs
offline from the same files:

    DSCP_DIST=/path/to/dist sh install.sh

See [`docs/reference/DEPLOYMENT.md`](docs/reference/DEPLOYMENT.md).

## Design decisions

Thirty-nine decisions are locked in [`docs/DECISIONS.md`](docs/DECISIONS.md), each recording the
alternative rejected and why. The load-bearing ones:

- **PyTorch** for training. llama.cpp cannot train - its backward pass is
  [broken on every modern architecture](https://github.com/ggml-org/llama.cpp/issues/18805).
- **Rust supervisor + embedded Python runtime.** Rust owns the network, OS integration, and
  parsing of untrusted tensors from other people's machines. Python owns only the training step.
- **Two workloads, sized by arithmetic (D21).** Pre-training from scratch at 1-2B, and LoRA/QLoRA
  at 7-40B. Pre-training 30-40B is 285 years on three of these machines, so it is not offered.
- **Nvidia first**, Apple Silicon in v2.
- **Never one deep pipeline.** 100 stages is 49.7% bubble and 1.7 GB of in-flight activations per
  stage. Hybrid groups instead.
- **Phi-accrual failure detection**, not fixed timeouts - and optimise *recovery*, not detection.
- **Public training data only in v1**, plus `tier1_only` on a job for sensitive work. Sending activations
  to peers is architecturally split learning, where reconstruction attacks are real.

---

## Documentation

[`docs/README.md`](docs/README.md) indexes every document, says which to read for which question, and is checked by the test suite so it cannot fall out of date.
New here? Read [`docs/design/REQUIREMENTS.md`](docs/design/REQUIREMENTS.md), then [`docs/DECISIONS.md`](docs/DECISIONS.md).
To pick up where work stopped, read [`docs/RESUME.md`](docs/RESUME.md).

---

## Quickstart

Needs a machine with an NVIDIA card (Linux or Windows) for each machine that trains, and one machine of any kind, a Mac included, to hold the pool.
No Python, Docker, Node or checkout on any of them.
The releases and the installer are public at [ToniBirat7/dscp](https://github.com/ToniBirat7/dscp); the source opens later (D36).

On the machine that will hold the pool:

```bash
curl -fsSL https://github.com/ToniBirat7/dscp/releases/latest/download/install.sh | sh   # Linux or macOS
dscp service install --coordinator   # keeps the pool running, with a nightly backup
dscp coordinator link                # prints a link that signs your browser in as the pool's owner
dscp coordinator invite              # prints a link for each machine that will join
```

On Windows the install is one line of PowerShell, as yourself, with no administrator:

```powershell
irm https://github.com/ToniBirat7/dscp/releases/latest/download/install.ps1 | iex
```

On every machine that lends its card, after the same install:

```bash
dscp join <the link>                 # no secret is typed or stored
dscp service install                 # starts at every login; or `dscp agent` to try it by hand
```

A machine with no Python builds its own runtime the first time it needs one, from the pool, and shows on the web page as idle when it is ready.
`dscp doctor` says what is missing on a machine that does not.
Submit a job from the web page.
The steps in full, with the options and the Windows and macOS builds, are in [`docs/reference/DEPLOYMENT.md`](docs/reference/DEPLOYMENT.md).

---

## Running the orchestrator from a checkout

Everything runs in Docker. No local Python or Node needed.

```bash
./scripts/ops/verify.sh          # ruff, mypy, both test images, cargo, the contrast audit, tsc
./scripts/ops/test.sh            # the test suite alone, with the mounts it needs
./scripts/ops/test.sh --torch    # the same, in an image with a CPU torch for the trainer tests

docker compose up daemon-bootstrap   # API on :8000
docker compose up dashboard          # UI on :3000
```

**Use the wrappers.** The Dockerfile bakes `daemon/` and `tests/` at build time, so a bare
`docker compose run` tests the last-built image and reports a false green; `test.sh` mounts the
working tree.

---

## Known limitations

Documented rather than hidden, here and in [`docs/reference/GOTCHAS.md`](docs/reference/GOTCHAS.md):

`POST /shard` has no callers. `allocate_layers()` sorts on VRAM only and ignores latency; it serves
the inference-era dispatcher, not training. `runner.py` base64-encodes tensors (33% waste) and
predates the current transformers layer API. Verification is `scripts/ops/verify.sh`; CI runs on pull requests (`.github/workflows/ci.yml`).

---

## Research

The consolidated research wiki is in [`.wiki-shareable-gpu/`](.wiki-shareable-gpu/). The ten raw
domain wikis live only on their `research/*` branches (`git checkout research/prior-art`), not on
`master`.

That corpus predates the Aug 2026 pivot and measured **inference decode** (8 KB activations at
seq=1). Training activations are ~4,000x larger, so read it alongside
[`docs/research/FEASIBILITY_REALITY_CHECK.md`](docs/research/FEASIBILITY_REALITY_CHECK.md) §2 rather than on its own.

## Contributing

The design is settled in [`docs/DECISIONS.md`](docs/DECISIONS.md) and the remaining work is laid out in [`docs/ROADMAP.md`](docs/ROADMAP.md).
The open research questions, each with the experiment that would settle it, are the most useful place to help: [`docs/research/RESEARCH_REGISTER.md`](docs/research/RESEARCH_REGISTER.md).
See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to run the checks, and [`SECURITY.md`](SECURITY.md) for what the trust model is and how to report a problem.
