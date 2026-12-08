# Documentation map

Start here. Every document in this project, what it answers, and the order it makes sense in.

One rule governs the whole set: **`DECISIONS.md` wins.** If any other document disagrees with it,
the other document is stale and should be fixed. Thirty-nine decisions are locked there, each with
what it rejected and why.

## Read this first, depending on what you need

| If you want to | Read, in order |
|---|---|
| Pick up where the last session stopped | [`RESUME.md`](RESUME.md) |
| Decide what the backlog waits on | [`research/OWNER_DECISIONS_2026-12.md`](research/OWNER_DECISIONS_2026-12.md) |
| Know what is next and what is blocked on a decision | [`ROADMAP.md`](ROADMAP.md) |
| Run v2.0's week-long acceptance test | [`design/PILOT.md`](design/PILOT.md) |
| Know what is still open, and what would settle it | [`ROADMAP.md`](ROADMAP.md), then [`research/RESEARCH_REGISTER.md`](research/RESEARCH_REGISTER.md) |
| Fix the next defect | [`BACKLOG.md`](BACKLOG.md) |
| Understand the project at all | [`../README.md`](../README.md), then [`DECISIONS.md`](DECISIONS.md) |
| Change anything | [`DECISIONS.md`](DECISIONS.md), then the design doc for the area |
| Know if this is even possible | [`research/FEASIBILITY_REALITY_CHECK.md`](research/FEASIBILITY_REALITY_CHECK.md) |
| Know what size model this pool can actually train | [`research/SCALE_DIRECTION.md`](research/SCALE_DIRECTION.md) |
| Know what a cable would change | [`research/WIRED_LINKS.md`](research/WIRED_LINKS.md) |
| Know why the split is by layers and not inside them | [`research/TENSOR_VS_PIPELINE.md`](research/TENSOR_VS_PIPELINE.md) |
| Connect machines with a cable, or see how wire + Wi-Fi works | [`design/HYBRID_NETWORK.md`](design/HYBRID_NETWORK.md) |
| See why a switch needs a peer outer sync, and how it works | [`design/PEER_SYNC.md`](design/PEER_SYNC.md) |
| Test a cable between two laptops, and measure it against Wi-Fi | [`reference/CABLE_TEST.md`](reference/CABLE_TEST.md) |
| See what stands between today's build and a one-click install for anyone, and the plan to close it | [`design/ZERO_SETUP.md`](design/ZERO_SETUP.md) |
| Work on the desktop app, or see how it stays in sync with the web | [`design/DESKTOP_APP.md`](design/DESKTOP_APP.md) |
| Know what we actually measured | [`spikes/`](spikes/), newest first |
| Work on the orchestrator | [`design/ORCHESTRATOR.md`](design/ORCHESTRATOR.md), [`reference/API.md`](reference/API.md), [`reference/GOTCHAS.md`](reference/GOTCHAS.md), [`reference/INCIDENTS.md`](reference/INCIDENTS.md) |
| Work on training internals | [`design/PIPELINE.md`](design/PIPELINE.md), [`spikes/SPIKE5_RESULTS.md`](spikes/SPIKE5_RESULTS.md), [`spikes/SPIKE6_RESULTS.md`](spikes/SPIKE6_RESULTS.md) |
| Work on evals and model quality verification | [`design/EVALS.md`](design/EVALS.md) |
| Ship it to a machine | [`reference/DEPLOYMENT.md`](reference/DEPLOYMENT.md), [`design/DISTRIBUTION_STRATEGY.md`](design/DISTRIBUTION_STRATEGY.md), [`spikes/SPIKE3_RESULTS.md`](spikes/SPIKE3_RESULTS.md) |
| Actually run it, or install a worker | [`reference/DEPLOYMENT.md`](reference/DEPLOYMENT.md) |
| Do the first two-machine day on the office network | [`reference/OFFICE_DAY.md`](reference/OFFICE_DAY.md) |
| Make a Windows laptop a test node over the tailnet and a cable | [`reference/WINDOWS_NODE.md`](reference/WINDOWS_NODE.md) |

## How the documents relate

Research constrains the decisions; the decisions constrain the design; the spikes test the design
and have sent three decisions back for revision.

```mermaid
graph TD
    REQ["design/REQUIREMENTS<br/>who and what for"]
    FEAS["research/FEASIBILITY<br/>what is physically possible"]
    PRIOR["research/PRIOR_ART<br/>what others solved"]
    RES["research/RESEARCH_FINDINGS<br/>engines, topology math"]
    DEC["DECISIONS<br/>39 locked, the authority"]
    ARCH["design/ARCHITECTURE<br/>the specification"]
    MODEL["design/MODEL_SUPPORT"]
    NET["design/NETWORKING"]
    HYB["design/HYBRID_NETWORK<br/>wire + Wi-Fi"]
    DESK["design/DESKTOP_APP<br/>tray + window"]
    DIST["design/DISTRIBUTION_STRATEGY"]
    PIPE["design/PIPELINE<br/>1F1B, microbatching"]
    ORCH["design/ORCHESTRATOR<br/>heartbeats, jobs"]
    API["reference/API + GOTCHAS"]
    S1["spikes/SPIKE1<br/>Wi-Fi reality"]
    S2["spikes/SPIKE2<br/>boundary autograd"]
    S3["spikes/SPIKE3<br/>Rust + runtime"]
    S4["spikes/SPIKE4<br/>hybrid topology"]
    S5["spikes/SPIKE5<br/>real-weight slicing"]
    S6["spikes/SPIKE6<br/>distributed LoRA"]
    S7["spikes/SPIKE7<br/>MoE slicing"]
    S8["spikes/SPIKE8<br/>tolerance calibration"]

    REQ --> DEC
    FEAS --> DEC
    PRIOR --> DEC
    RES --> DEC
    DEC --> ARCH
    ARCH --> MODEL
    ARCH --> NET
    NET --> HYB
    HYB --> DESK
    DEC --> DESK
    ARCH --> DIST
    ARCH --> PIPE
    ARCH --> ORCH
    ORCH --> API
    S1 -.revised D6.-> DEC
    S2 -.revised D14.-> DEC
    S3 -.revised D4.-> DEC
    ARCH --> S7
    S8 -.calibrated D14.-> DEC
    S4 --> PIPE
    S5 --> PIPE
    S6 --> PIPE
    S6 --> ORCH
```

Dotted edges are the ones worth noticing: **three of the eight spikes sent a decision back for
revision, and a fourth calibrated one.** That is the point of running them before building.

## Every document

### The authority

| Document | Answers |
|---|---|
| [`DECISIONS.md`](DECISIONS.md) | The 39 locked decisions, what each rejected, and which spike revised it |
| [`design/ELASTIC_PARTICIPATION.md`](design/ELASTIC_PARTICIPATION.md) | Research: joining and leaving mid-run, per-step quorum, staleness, participant identity. Proposal, not a decision |
| [`design/PILOT.md`](design/PILOT.md) | The plan for v2.0's acceptance test: a week-long run, a two-machine dry run first, what is checked each day and what decides pass or fail |
| [`ROADMAP.md`](ROADMAP.md) | Sprints A-K and the zero-setup sprints (L-U) in build order, what each delivered, how each was accepted, and what remains open |
| [`BACKLOG.md`](BACKLOG.md) | **Status.** Every open defect from the 2026-11-03 audit, ranked P0 to P3, in the order to fix them, with what has been fixed since |
| [`AUDIT.md`](AUDIT.md) | **History, not status.** The 2026-08-26 gap audit and how each gap was closed; what is open now is in the roadmap |

### `design/` - what we are building

| Document | Answers |
|---|---|
| [`REQUIREMENTS.md`](design/REQUIREMENTS.md) | Who this is for, on whose hardware, and what counts as done |
| [`ARCHITECTURE.md`](design/ARCHITECTURE.md) | The specification: topology, job lifecycle, failure, privacy |
| [`MODEL_SUPPORT.md`](design/MODEL_SUPPORT.md) | Which architectures we split, and why the rest stay single-node |
| [`NETWORKING.md`](design/NETWORKING.md) | QUIC against TCP, AP isolation, how peers reach each other |
| [`HYBRID_NETWORK.md`](design/HYBRID_NETWORK.md) | Wire + Wi-Fi (D28): every interface advertised, the cable dialled first with zero configuration, link probes, wired islands, the heavy path to the orchestrator, inference across stages, and what was verified |
| [`PEER_SYNC.md`](design/PEER_SYNC.md) | Outer sync among the groups on a switch instead of through the orchestrator's one port: measured need, the plan and fallback, why the average is the same bytes, build order |
| [`DESKTOP_APP.md`](design/DESKTOP_APP.md) | The desktop app (D31): tray and window over the worker, the files it shares with the agent, pausing, pairing with the web, measured cost, per-platform installers |
| [`ZERO_SETUP.md`](design/ZERO_SETUP.md) | The plan for open-sourcing as a framework nobody has to configure: an audit of every manual step today, the coordinator in the binary, joining by link, self-provisioning, one problem catalogue, live pages, inference as a first-class use, encryption, coordinator succession, and the build order (Sprints L-U). Decided as D36-D39 |
| [`DISTRIBUTION_STRATEGY.md`](design/DISTRIBUTION_STRATEGY.md) | Packaging, signing, one-click install, honest installer size |
| [`PIPELINE.md`](design/PIPELINE.md) | Microbatching and 1F1B: what each buys, measured memory, transport deadlocks |
| [`ORCHESTRATOR.md`](design/ORCHESTRATOR.md) | Worker heartbeats, phi-accrual health, job admission and planning |
| [`PARTICIPANT_SERVICE.md`](design/PARTICIPANT_SERVICE.md) | Device identity, sessions, history, and the web application a student actually uses |
| [`EVALS.md`](design/EVALS.md) | Small-model evaluation and quality guards (D14, D21): regression eval, finished-job eval, held-out perplexity, 150-question micro-benchmarks, and problem codes |

### `research/` - why the decisions are what they are

| Document | Answers |
|---|---|
| [`FEASIBILITY_REALITY_CHECK.md`](research/FEASIBILITY_REALITY_CHECK.md) | Memory and bandwidth arithmetic; what is impossible regardless of engineering |
| [`RESEARCH_FINDINGS.md`](research/RESEARCH_FINDINGS.md) | Engine survey, topology maths, training bounds |
| [`PRIOR_ART.md`](research/PRIOR_ART.md) | What to take from Petals, exo, prima.cpp, DiLoCo, DeMo, rCUDA |
| [`SCALE_DIRECTION.md`](research/SCALE_DIRECTION.md) | Why D21 sizes the two workloads where it does: the memory, compute, churn and data-plane arithmetic behind pre-training at 1-2B and LoRA at 7-40B |
| [`EXTERNAL_REVIEW_2026-09-07.md`](research/EXTERNAL_REVIEW_2026-09-07.md) | An outside architecture review of the same churn requirement, adjudicated claim by claim against our own measurements |
| [`EXTERNAL_REVIEW_2026-10-02.md`](research/EXTERNAL_REVIEW_2026-10-02.md) | Two outside blueprints (the intranet swarm, the native CUDA stack) checked claim by claim: what was already decided, what is adopted, which figures were never measured, and why D38 puts a kernel inside the trainer |
| [`TENSOR_VS_PIPELINE.md`](research/TENSOR_VS_PIPELINE.md) | Why the model is cut at layer boundaries and never inside a matrix: this pool's round trips against the all-reduces of tensor parallelism, what others measured on home hardware, what a machine with several cards should run, and where speculative decoding and interleaved schedules stand |
| [`WIRED_LINKS.md`](research/WIRED_LINKS.md) | What connecting machines by cable changes and what it does not: node-a's actual ports, the compute-to-network ratio per workload, why the outer step barely moves, and the wired-island architecture |
| [`LITERATURE_2026-10.md`](research/LITERATURE_2026-10.md) | Literature review (2024 to late 2025) on training over slow networks: Streaming DiLoCo, INTELLECT-1/2, SparseLoCo, and Zero Bubble schedules read against D21, D28, D32, D34, D35, D37, D38, D39 |
| [`RELAYED_MACHINE.md`](research/RELAYED_MACHINE.md) | A machine that reaches the pool only through a relay: what the pilot measured, what crosses the link per workload, the owner's three ways to a direct path, placement by measured uplink, and SparseLoCo as the experiment for pre-training |
| [`REAL_USERS_2026-11.md`](research/REAL_USERS_2026-11.md) | What stands between DSCP and a person who is not us, in the order they meet it: the facts (no public download, no Windows run, the stranger test never run), what exo, GPUStack and GPUnion teach, the owner's four decisions, and the plan |
| [`OWNER_DECISIONS_2026-12.md`](research/OWNER_DECISIONS_2026-12.md) | Every decision the backlog waits on (D119 retention, D100/D111 speed-aware split, D101/D103 dial order, D114, D20, the release and eight smaller calls), each with its evidence, options, a recommendation and its cost |
| [`PLATFORMS_2026-11.md`](research/PLATFORMS_2026-11.md) | NVIDIA only, on every OS and CPU (D40): the machine-by-machine matrix with the torch build and driver each needs, what the code does on each today, what Windows and macOS impose (firewall, paths, TDR, notarization), and the order the gaps close in |
| [`HETEROGENEOUS_COMPUTE_2026-11.md`](research/HETEROGENEOUS_COMPUTE_2026-11.md) | Can a Mac, an AMD or an Intel GPU lend compute: the vendor x OS x role matrix against the code and the platforms in November 2026, the external draft's eight claims checked (the wire is engine neutral, the planner is already memory weighted, whole weights cross the outer sync), the phases that would let a Mac serve and then fine-tune, and a proposed D41 for the owner |
| [`AUDIT_2026-11-03.md`](research/AUDIT_2026-11-03.md) | The six read-only audits behind the backlog (worker, coordinator, training, inference, UI, install), each finding with its scenario and quoted line; evidence, not status |
| [`UX_2026-11-04.md`](research/UX_2026-11-04.md) | The web and desktop read as the student, the researcher and the operator use them, with a seeded demo pool screenshotted at phone and desk width: the false screens, the missing features, a phased plan and the owner's questions |
| [`RESEARCH_REGISTER.md`](research/RESEARCH_REGISTER.md) | Which research questions are locked and what would unlock them, which are open and what experiment settles each |

### `spikes/` - what we actually measured

Each spike was run before the thing it validates was built. Results are measurements, not claims.

| Document | Measured | Consequence |
|---|---|---|
| [`SPIKE1_RUNBOOK.md`](spikes/SPIKE1_RUNBOOK.md) | how to run the network check | the method, so results are reproducible |
| [`SPIKE1_RESULTS.md`](spikes/SPIKE1_RESULTS.md) | 26.6 and 9.8 MB/s between two laptops | **revised D6**: 4-6 stages, not 10 |
| [`SPIKE2_RESULTS.md`](spikes/SPIKE2_RESULTS.md) | autograd exact across a boundary | **revised D14**: tolerance, not hashing |
| [`SPIKE3_RESULTS.md`](spikes/SPIKE3_RESULTS.md) | Rust supervisor, embedded runtime, filesystem limits | **revised D4**: relocatable interpreter, not a venv |
| [`SPIKE4_RESULTS.md`](spikes/SPIKE4_RESULTS.md) | hybrid topology and DiLoCo convergence | confirmed the G x P shape |
| [`SPIKE5_RESULTS.md`](spikes/SPIKE5_RESULTS.md) | 19/19 on real weights; the true boundary contract | fixed `runner.py`, which could never have worked |
| [`SPIKE6_RESULTS.md`](spikes/SPIKE6_RESULTS.md) | two machines, two GPUs, `max diff 0.000e+00` | the first real distributed training run |
| [`SPIKE7_RESULTS.md`](spikes/SPIKE7_RESULTS.md) | Mixtral-8x7B plans onto six 6 GB laptops | whether MoE needs expert parallelism, and why it does not |
| [`SPIKE8_RESULTS.md`](spikes/SPIKE8_RESULTS.md) | CPU vs CUDA diverges 144x more than CPU vs CPU | what D14's verification tolerance actually has to be |
| [`PILOT_DRY_RUN_RESULTS.md`](spikes/PILOT_DRY_RUN_RESULTS.md) | the week's dry run on node-a and node-c, 2026-11-01 to 11-05: five rows pass, three fail | not passed: a dead card, D24 and two leaks; W30 and D27 open, the next run needs a bigger corpus and a direct link |
| [`GOLDEN_RUN.md`](spikes/GOLDEN_RUN.md) | one stage, then two, then three GPUs in one pipeline | host RAM was the true ceiling; the planner was 42% under on memory; reachability is not throughput |

### `reference/` - operating the existing Python daemon

| Document | Answers |
|---|---|
| [`API.md`](reference/API.md) | Endpoint reference for the coordinator and worker protocol |
| [`DEPLOYMENT.md`](reference/DEPLOYMENT.md) | Installing, running `dscp coordinator` and `dscp join`, TLS, containers, cross-builds, and release signing |
| [`COMMANDS.md`](reference/COMMANDS.md) | Every command for building, testing, running, releasing, benchmarking and fuzzing |
| [`GOTCHAS.md`](reference/GOTCHAS.md) | Things that will bite you, found the hard way, by topic |
| [`INCIDENTS.md`](reference/INCIDENTS.md) | The same kind of lesson by date: each defect found on hardware, what it cost, what now guards it |
| [`SESSION_LOG.md`](reference/SESSION_LOG.md) | What each working session did and planned, dated, newest first: the history RESUME.md no longer carries |
| [`CABLE_TEST.md`](reference/CABLE_TEST.md) | How to prove, with two laptops, that a cable carries DSCP's data and how much faster it is than Wi-Fi (O11) |
| [`OFFICE_DAY.md`](reference/OFFICE_DAY.md) | Runbook for the two-machine hardware acceptance day on the office network |
| [`WINDOWS_NODE.md`](reference/WINDOWS_NODE.md) | A Windows laptop as a test node: OpenSSH over Tailscale and a cable, firewall, one data drive |

## Where the code lives

| Path | Holds |
|---|---|
| `daemon/` | the orchestrator: API, scheduler, model profiling, wire format |
| `daemon/scheduler/` | topology solver, phi-accrual failure detection, job queue |
| `daemon/pipeline/` | 1F1B scheduling |
| `daemon/net/` | the data plane: framing, the duplex channel, which of a peer's addresses to try (`endpoints.py`) and dialling them (`paths.py`) |
| `daemon/models/` | config profiling, the stage boundary contract, the DiLoCo outer step, and generation across stages |
| `worker/` | the Rust supervisor (interfaces and link probes in `netif.rs`, `probe.rs`) and its embedded Python trainer |
| `scripts/spikes/` | the spike programs, each producing one of the results above |
| `scripts/ops/` | provisioning, node setup, release, the experiment runners (`o1_momentum.py`, `bench_sync.py`), and `netns_pair.py`, two machines and a cable on one laptop |
| `tests/` | unit and integration; no GPU required |
| `dashboard/` | the web UI |
| `desktop/` | the desktop app (D31): `src/` the window, `src-tauri/` the tray and the agent it runs |

## Conventions for these documents

- One sentence per line in long markdown, so diffs are readable.
- No em dashes.
- A results document records what was measured, including what it does **not** establish.
- If a document and `DECISIONS.md` disagree, fix the document.
- `tests/unit/test_docs.py` enforces that this index lists every document and that no document
  references one that does not exist. Adding a document without listing it here fails the suite.
