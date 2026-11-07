# From a pilot to real users (2026-11-07)

The owner's direction, restated on 2026-11-07: this is not a student exercise; it is meant to reach real people.
Their earlier words, which this plan keeps: one-shot install that detects and configures each machine on Linux, Windows and macOS; no crashes; security; inference as complete as llama.cpp's (every modality the model has, tool calls); training shown live on the web and in the app; flaws found, written down and fixed one by one (2026-10-30, 2026-11-03, 2026-11-05).
This document asks one question: **what stands between DSCP and a person who is not us using it, in the order they meet it**, and answers it from the code, the pilot week and what comparable tools that people actually use have learned.

## 1. Where it stands, as facts

- **Nobody outside can install it.** The repository is private, so `https://github.com/ToniBirat7/shareable_gpu_compute/releases/latest/download/install.sh` answers 404 to anyone not signed in as the owner (checked 2026-11-07). D36 makes it public after the pilot and Sprints L and M; neither condition holds yet.
- **The pilot's dry run did not pass** (`spikes/PILOT_DRY_RUN_RESULTS.md`, 5 pass, 3 fail, 1 for a person). Its causes are fixed on `claude/backlog-4`, which waits on round 7 on the GPU.
- **Windows and macOS have never run it.** Both build from Linux (R, 2026-10-09 and 10-15); neither has executed on its own OS. A university's student laptops with NVIDIA cards are mostly Windows.
- **The zero-setup acceptance test has never run** (`design/ZERO_SETUP.md` section 1: two strangers, two wiped machines, no terminal, a job across both within ten minutes, a prompt answered by the pool). Every rung of it is built and tested in namespaces; the cable rung, mDNS beside avahi and a wiped second machine are not tried on hardware (Sprint M, second part).
- **Inference has run on one card at up to 360M**, never split across two real machines (Sprint Q). It has no tool calls, no image input, no `/v1/completions` (BACKLOG, *What is missing*).
- **CI has never run** (`.github/workflows/ci.yml`, pull requests and by hand only).
- **The strongest part is what nobody else has**: training that survives a room emptying every night and people arriving and leaving (the week trained through 3 nights and 27 arrivals), credits, a coordinator any machine can take over, and a sealed data plane.

## 2. What comparable tools teach

**exo** (Exo Labs) is the reference for "it just works" on personal hardware: devices find each other, the model is split by how they are connected, an OpenAI-compatible API and a chat page, nothing configured ([review](https://aicoolies.com/reviews/exo-review), [deep dive](https://medium.com/@leif.markthaler/deep-dive-exo-distributed-ai-inference-on-consumer-hardware-068e341d8e3c)).
It is inference only, Apple-first, and mixed hardware is its weak case (one report: 48 tok/s on one GPU fell to 5 tok/s across an MLX and a CUDA node).
What it proves: people adopt a pool when the first thing it gives them is **a model bigger than their own machine can run, answering in a chat**, with no setup.
Its broadcast discovery fails under campus AP isolation, which is why DSCP's first rung is a link (`PRIOR_ART.md`).

**GPUStack** manages GPU clusters for serving with vLLM and SGLang; its workers are Linux-only, Windows through WSL2, macOS not at all, and it needs Docker and the NVIDIA Container Toolkit ([repository](https://github.com/gpustack/gpustack), [2026 review](https://www.promptquorum.com/power-local-llm/gpustack-review)).
The open space it leaves: **a native worker on a Windows laptop with an NVIDIA card, no Docker**, which is the machine a student actually owns.

**GPUnion** is the closest deployment to ours: 22 GPUs on 11 campus machines, six weeks, providers joining voluntarily ([arXiv 2507.18928](https://arxiv.org/html/2507.18928)).
Two findings bear on DSCP directly:
- Providers joined because they kept **an instant kill switch** (stop, pause, leave without asking anyone); the authors rate it above any other feature for adoption. DSCP has it (pause, the guards, Quit); it must stay one press and be the first thing the app shows.
- What students used was **a whole idle GPU for their own code** (Jupyter and containers): interactive debugging sessions rose 40%. DSCP runs only jobs it understands (a model, a dataset, LoRA or pre-training, inference). That is a different product; section 4 asks the owner about it.

**Prime Intellect, Nous Psyche, Pluralis** ([overview](https://www.spheron.network/blog/decentralized-llm-training-pluralis-prime-intellect-nous-psyche/), [OpenDiLoCo](https://www.primeintellect.ai/blog/opendiloco)) train with DiLoCo-family methods across the internet, and want 40 to 80 GB cards; they are research networks, not something a department installs.
DSCP's split of a model across consumer cards is the part they do not do, and D21's 1-2B pre-training is its showcase rather than what most people will run first.

## 3. The gaps, in the order a real person meets them

| # | Who meets it | Gap | Kind |
|---|---|---|---|
| G1 | anyone | Cannot download it (private repository) | owner's decision, gated by D36 |
| G2 | the first department | A week does not run unattended yet (the dry run) | code fixed on `claude/backlog-4`; a second dry run |
| G3 | a student with a Windows laptop | No Windows worker has ever run | needs a Windows machine with an NVIDIA card, or a Windows CI runner for everything but the GPU |
| G4 | a student on a Mac | No macOS worker has run; Apple GPUs do not train here (v2) | needs a Mac |
| G5 | anyone joining | Some refusals are still raw sentences, not problems with a remedy (AG-3's eight: a bad link, an unreachable pool, a taken name, no room for the runtime, a storage change during a job, a pool that cannot fit the model, a service installed before joining) | code, today |
| G6 | the first person who tries the chat | Inference split across two real machines has not run; above 360M it has not run | hardware, node-a and node-c |
| G7 | anyone using the API from a tool (an editor, an agent, Open WebUI) | No `tools`, no `/v1/completions`, no image input | code |
| G8 | the owner of a pool | The zero-setup test with a real stranger on a wiped machine | people and a second machine |
| G9 | anyone reading the code | CI has never run; no public issue path | owner's decision (runner minutes), then code |

Where each stands on 2026-11-07 evening:

- G1: releases are public at ToniBirat7/dscp from 0.12.10 on (the owner's word, 2026-11-07).
- G2: the code is merged and in 0.12.10 (round 7 green on the GPU); the second dry run is next.
- G3 and G4: D40 decides them, NVIDIA only on every OS. Windows and macOS have release binaries, installers, start at login and the guards, run on CI runners; a Mac lends no GPU by design. Left: a real Windows laptop with a card (PLATFORMS step 8).
- G5: done, `claude/first-hour`, merged.
- G6: done the same evening, on the fifth run. Yi-1.5-6B-Chat (llama, 12.12 GB in bf16, which neither card holds alone: node-c had 9.9 GB free beside another person's process, node-a 6.1) was placed as layers 0 to 21 on node-c and 21 to 32 on node-a, over Tailscale (0.6 to 1.5 MB/s, a relayed path), and answered an unmodified `openai` client: a 63-token answer in 10.8 s, a stream whose first piece came at 0.78 s and then 8.5 pieces a second, and a 400 in OpenAI's shape for a tool call, since Yi's chat template takes no tools (G7's tool loop passed on Qwen). The four runs before it each found a defect: Hermes-2-Pro-Mistral-7B is refused for its sliding window (I18, now at the submission, I21); Qwen2.5-7B-Instruct no longer fit once node-c's card lost 2.3 GB to another process; and node-c was condemned 80 s after registering because the worker searched for a cable before it heartbeated (W30). The runner is `dscp/g6/g6_run.py`; the record is in its `run-*/g6.json`.
- G7: tools and `/v1/completions` merged; an unmodified `openai` client's tool loop passed 5 of 5 on the GPU (`scripts/ops/serve_check.py`). Image input is left.
- G8 and G9: CI runs by hand on Linux, Windows and macOS; the stranger test needs a person.

## 4. Decisions only the owner can take

**Answered 2026-11-07:**
- Releases go out now from a public repository, [ToniBirat7/dscp](https://github.com/ToniBirat7/dscp), that holds only the signed binaries, the installer and a README; the source stays private until D36's conditions hold. Created the same day; its first release is 0.12.10 (`claude/public-releases` points the binary, `install.sh` and `release.sh` at it).
- Windows is tested on a CI runner, not a laptop: `worker-windows` in `.github/workflows/ci.yml`, run by hand with `windows_only`. A runner has no NVIDIA card, so the GPU path on Windows stays untested.
- Lending a whole GPU to a person's own code is recorded, not built.
- Who the first real users are is still open.

The questions as they were asked:

1. **When the repository goes public**, or whether releases go out first from a public repository that holds only the signed binaries and the installer, so a pilot department can install before the source is opened.
2. **A Windows machine with an NVIDIA card for testing**, or a student's laptop for a day; and whether CI may run a Windows job (GitHub's free minutes for a private repository count Windows at twice the rate).
3. **Whether DSCP should also lend a whole idle GPU to a person's own code** (GPUnion's finding), beside the jobs it runs itself. It would be a new decision beside D1 and D21, not a feature.
4. **Who the first real users are**: a named lab or class, how many machines, which week.

## 5. The plan

Each step is done when its check passes on real machines, not when a namespace test passes (RESUME's first rule).

1. **Stability** (today): round 7, merge `claude/backlog-4`, cut and publish 0.12.10; then `claude/uplink-placement` on the GPU and merged.
   Done when 0.12.10 is on both pool machines and `verify.sh` is green on it.
2. **Every refusal a person can act on is a problem** (G5, today, no GPU): AG-3's eight, in `daemon/problems.json`, in the terminal, the app and the page.
   Done when each is raised by a test that reproduces it.
3. **Inference a tool can use** (G7): `tools` and `tool_choice` on `/v1/chat/completions` through the model's own chat template, tool calls parsed back into OpenAI's shape, streamed; then `/v1/completions`; image input after, for models that have it.
   Done when an unmodified OpenAI client's tool loop runs against the pool, on the GPU.
4. **A model bigger than one card, across node-a and node-c** (G6), the exo case: placed across both, answering in the chat page, tokens per second recorded over the relay and, once there is one, the direct path.
   Done when the run is in `research/` with its numbers.
5. **The second dry run** (G2), on 0.12.10, with PILOT.md's larger corpus and step 7 (a direct path), judged by `pilot_verdict.py`.
6. **Windows** (G3), the moment a machine exists: the worker, the app, the firewall rule, the guards (fullscreen, battery), a LoRA job and a chat across it and node-c.
7. **The stranger test** (G8) on a wiped machine, then public (G1, G9) on the owner's word.

## 6. Sources

- [exo review](https://aicoolies.com/reviews/exo-review), [exo deep dive](https://medium.com/@leif.markthaler/deep-dive-exo-distributed-ai-inference-on-consumer-hardware-068e341d8e3c)
- [GPUStack](https://github.com/gpustack/gpustack), [GPUStack review 2026](https://www.promptquorum.com/power-local-llm/gpustack-review)
- [GPUnion: Autonomous GPU Sharing on Campus](https://arxiv.org/html/2507.18928)
- [Decentralized LLM training, 2026 guide](https://www.spheron.network/blog/decentralized-llm-training-pluralis-prime-intellect-nous-psyche/), [OpenDiLoCo](https://www.primeintellect.ai/blog/opendiloco)
- [NotebookOS: GPU idleness in notebook sessions](https://arxiv.org/pdf/2503.20591)
