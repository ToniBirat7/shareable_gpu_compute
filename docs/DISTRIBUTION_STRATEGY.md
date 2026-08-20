# The Client Problem: Shipping a "Just Works" GPU-Sharing Binary

Companion to `FEASIBILITY_REALITY_CHECK.md`, which asked whether the compute math works.
This one asks: can we ship a thing that people install once and forget?

The **language decision lives in `ARCHITECTURE.md` section 2**, which concluded Rust. Everything here (packaging, signing, onboarding) is language-independent.

---

## 1. Short answer

**Is it hard?** The binary is not hard. The *"no other hassle"* is very hard, and it is where volunteer-compute projects actually die.

**Has it been researched?** Not as research, because it is not a research problem. It is a solved engineering problem with a 24-year track record (BOINC, 2002) and a modern reference implementation you can read (Ollama). There are no open questions. There is a lot of unglamorous work.

**Should you build one?** Yes, eventually. Not first, and not the way you are probably imagining.

Here is the uncomfortable reframing: **the client is likely 60-70% of your total engineering effort, and none of it is the interesting part.** In the previous document I said the hard part is not the GPU math. This is where that hard part actually lives.

One useful finding up front, because it changes the previous document's conclusion: **the AP-isolation blocker has a real solution, and it is Tailscale's DERP relay design.** See section 4.

---

## 2. Decomposing "no hassle"

"Just works" is five separate problems with wildly different difficulty. Conflating them is why this looks harder than it is.

| # | Problem | Difficulty | Why |
|---|---|---|---|
| 1 | Ship one file per OS that runs | **Easy** | Rust static binary. Genuinely solved. |
| 2 | Use whatever GPU is present | **Hard** | CUDA vs Metal vs ROCm vs Vulkan, times driver versions. Section 3. |
| 3 | Find and reach other machines | **Medium, was Hard** | Solved by borrowing WireGuard + relay design. Section 4. |
| 4 | Get past OS gatekeepers without looking like malware | **Medium and expensive** | Your app is a P2P daemon pinning the GPU. That is malware's exact signature. Section 5. |
| 5 | Be something a person leaves running | **Hardest** | Battery, heat, fan noise, trust. Not a coding problem. |

Note the shape. Problems 1 and 3 are basically done for you by existing tools. Problem 2 you should refuse to solve. Problems 4 and 5 are the real cost, and neither is technically interesting.

---

## 3. The GPU runtime matrix, and why you must not build it

This is the piece people underestimate. Supporting "Nvidia and Mac" means shipping and correctly selecting among:

| Backend | Platform | Notes |
|---|---|---|
| CUDA | Nvidia | Multiple toolkit majors, driver-version-coupled, ~1-3 GB when bundled |
| Metal | Apple Silicon | Ships with macOS, no bundling needed, the easy one |
| ROCm | AMD | Large, fragile, narrow official GPU support list |
| Vulkan | Everything | Universal fallback, slower, saves you |
| CPU | Everything | Always-works floor |

The [Python packaging ecosystem has no concept of GPUs at all](https://pypackaging-native.github.io/key-issues/gpus/): no way to mark a wheel as needing CUDA, which is why PyTorch runs its own package index and RAPIDS encodes CUDA versions into package names (`cudf-cu12`, `cudf-cu13`). This is not a gap you can close from the outside.

Ollama's answer, which you should copy: **platform-specific installers that bundle the whole runtime**, plus [detection logic that probes PCI vendor IDs](https://github.com/ollama/ollama/blob/main/scripts/install.sh) (`10DE` Nvidia, `1002` AMD) and picks a backend.

**The strategic decision: do not implement this layer. Embed a project that already did.**

llama.cpp / GGML already ships CUDA, Metal, Vulkan, ROCm, and CPU backends with runtime selection, is C++ with a clean embedding API, and is the engine under Ollama and LM Studio. Wrapping it costs you weeks. Reimplementing it costs you the project.

The tradeoff is real and worth stating: llama.cpp gives you GGUF and inference. It does not give you a training-capable autograd graph. So this choice implicitly commits you to **Tier 1 (distributed inference) first**, which is what the feasibility document recommended anyway on independent grounds. If you later want Tier 2 QLoRA fine-tuning, that path runs through PyTorch, and PyTorch means Python, and Python means containers or a much worse install story. Know that you are choosing this now.

---

## 4. Networking: the AP-isolation problem has an answer

The previous document flagged campus client isolation as potentially fatal: peers on the same SSID cannot reach each other at layer 2, so no amount of good software helps.

That was correct about the constraint and wrong about the conclusion. Here is the fix.

**What not to do:** exo does [automatic discovery via UDP broadcast every 2.5 seconds](https://github.com/exo-explore/exo). Elegant on a home LAN. **Silently dead under AP isolation**, because broadcast between clients is exactly what isolation blocks. If you write your own mDNS/UDP discovery, you are building the one mechanism guaranteed to fail on the network you are targeting.

**What to do:** copy [Tailscale's architecture](https://tailscale.com/blog/nat-traversal-improvements-pt-1). The relevant property is subtle and important:

> Every connection technically begins via DERP, then upgrades to a direct link if possible.

DERP (Designated Encrypted Relay for Packets) is a TLS relay on port 443. Because connections *start* relayed and only opportunistically upgrade to direct P2P, **connectivity never depends on hole-punching succeeding.** Tailscale reports >90% direct-connection success; the other 10% still work, just relayed. Relays never decrypt: they forward ciphertext, so end-to-end encryption holds.

Under campus AP isolation you land in that fallback tier. Traffic goes laptop → relay → laptop instead of laptop → laptop. You pay an extra hop of latency and the relay's bandwidth. You do not fail.

And per section 2 of the feasibility document, you have latency headroom: compute dominates communication by roughly 6x at training sequence lengths. A relay hop eats into that margin. It does not erase it.

Three ways to use this:

1. **Require Tailscale as a prerequisite.** Zero networking code. Fastest path to a working pilot. Costs you the "no hassle" promise, since users install two things.
2. **Embed a WireGuard mesh** so the binary joins by itself, one install. The right long-term answer. Note that Tailscale's own embeddable library (`tsnet`) is Go; from Rust the path is either a WireGuard crate plus your own relay, or shelling out to a bundled `tailscaled`. Defer this until the pilot works.
3. **Self-host `headscale`** (open-source control server) plus your own relay on a cheap VPS, so the university keeps control and there is no third-party dependency. Best for an institutional pitch.

Port forwarding, STUN servers, and hand-rolled NAT traversal: skip all of it. This is a solved problem and solving it again is a year you do not have.

---

## 5. The trust tax nobody budgets for

Your application is a background daemon that opens peer connections, runs the GPU at 100%, and accepts work from the network.

That is, feature for feature, the behavioural signature of a cryptominer. Windows Defender [flags exactly this pattern as `Win32/Coinminer`](https://learn.microsoft.com/en-us/answers/questions/487819/why-is-my-app-being-detected-as-a-win32-coinminer), routinely, on legitimate software.

What this costs:

- **Windows.** SmartScreen judges publisher reputation and file-hash reputation. An unsigned binary starts at zero reputation *for every new version*. Microsoft's Artifact Signing is ~$10/month; traditional OV certificates run roughly $60-400/year. [SignPath Foundation signs qualifying open-source projects for free](https://signpath.org/), which is your route.
- **macOS.** Developer Program is $99/year, and notarization is mandatory or Gatekeeper blocks the app outright.
- **Antivirus.** Budget for submitting false-positive reports to vendors. Recurring, not one-time.
- **Reputation lag.** Even signed, a fresh binary can trip warnings until its hash accumulates download history.

Two consequences for strategy. First, this is a real six-month tail of unglamorous work, and it is invisible until the moment it blocks every user at once. Second, it is another argument for a **closed university cohort**: inside one department you can hand-walk twenty people past a SmartScreen prompt. You cannot do that for twenty thousand strangers.

---

## 6. The four options

| | Native binary | Container | Python package | Browser / WebGPU |
|---|---|---|---|---|
| Model | Ollama | Docker image | exo, current DSCP | WebLLM, AI Grid |
| Install effort | One file | Install Docker first | `pip`, needs Python 3.12+ | **None** |
| GPU access | Full | Full on Linux, **broken on macOS** | Full | Limited |
| Reaches non-technical users | Yes | No | No | Yes |
| Your build cost | High | **Lowest** | Low | Medium |
| Signing needed | Yes | No | No | No |
| Model size ceiling | Any | Any | Any | ~3B, ~4 GB |

Three things worth pulling out.

**Docker disqualifies itself on Mac.** Docker Desktop on macOS runs a Linux VM with no Metal passthrough. Half your target hardware is Apple Silicon whose entire value is unified memory. Containers are excellent for your *development and testing* loop, and this repo already uses them well. They cannot be the student-facing client.

**Python is the trap you are currently in.** DSCP is Python. Requiring a student to have Python 3.12, a working CUDA-matched PyTorch, and a virtualenv is not "no hassle", it is a support burden that will consume you. Ollama is written in Go for exactly this reason. This is the single most consequential decision in the whole document, and section 8 deals with it.

**WebGPU is a genuinely interesting hedge.** It is [supported across Chrome, Safari, and Firefox with >90% desktop coverage](https://www.programming-helper.com/tech/webgpu-2026-browser-gpu-api-wgsl-ai-inference), needs zero install, zero signing, and sidesteps the entire trust tax. [AI Grid already turns browser tabs into a distributed inference cluster](https://www.webgpu.com/showcase/browser-ai-llms-share-gpu-compute/). The ceiling is real: roughly 3B parameters at 4-bit, no persistent background execution, and no access to the full VRAM you are trying to pool. It cannot be your main client. It is an outstanding **onboarding and demo** surface: a URL that makes someone a contributor in ten seconds, with the native client as the upgrade path.

---

## 7. Recommended direction

### Phase 0: Prove it before packaging it
Do not write an installer for something that does not work yet. Get three machines cooperating with manual setup and ugly commands. The client is a distribution decision, and distribution decisions made before the product works are always wrong.

Concretely: require Tailscale as a prerequisite (option 1 in section 4). It buys you correct networking for zero code and lets you find out immediately whether the compute story holds.

### Phase 1: One binary, install script, CLI only
Target: a CS student is contributing within two minutes.

- **Rust**, single static binary, no runtime dependency (see `ARCHITECTURE.md` section 2 for why, over both C++ and Go).
- **Vendor llama.cpp** for GPU backends. Do not write CUDA.
- **Require Tailscale as a prerequisite at first**; embed a mesh later. Do not hand-roll NAT traversal.
- `curl -fsSL <you>/install.sh | sh` on Unix, `.ps1` on Windows, exactly Ollama's shape.
- Start signing now. Reputation accrues over months, so the certificate you buy in month one is what makes month six painless.

### Phase 2: Tray app for everyone else
Only after Phase 1 has real users.

First choice is **no desktop framework at all**: serve the UI from the binary over `127.0.0.1` and let the browser render it, as Ollama and exo do. Zero bundle cost, zero extra signing surface. See `ARCHITECTURE.md` section 5.

If a tray icon and reboot-persistence later become the top complaint, use **[Tauri](https://tauri.app/)**, not Electron: 3.2 MB versus 85 MB for a hello-world, ~5x less RAM, ~4x faster cold start, OS webview instead of bundled Chromium. Tauri is Rust, so the language choice already accommodates it.

Non-negotiable features, because they are what "leave it running" actually means:
- Visible on/off switch, and it must be instant.
- Battery-aware: pause on battery by default. A laptop is not a server.
- Thermal-aware: yield when the machine is hot or the user is gaming.
- A live view of what you contributed and what you got back.

### Phase 3: WebGPU onboarding page
A URL that runs a small model in-browser and joins the pool. Costs a weekend, no signing, and converts curiosity into contribution instantly.

### Order of operations, stated plainly
Correctness, then one binary, then GUI, then browser. Every project that inverts this ships a beautiful installer for something that does not work.

---

## 8. The hard truth about the current codebase

DSCP is Python: FastAPI, PyTorch, Hivemind, SQLModel, 664 tests, and a genuinely good operational surface.

**Python is the wrong language for the client.** Not for the server, not for the orchestrator, not for research. For the thing a student installs on a laptop. Bundling a Python interpreter, a CUDA-matched PyTorch, and a dependency tree into a signed one-click installer is a category of pain you should decline. Ollama is Go for exactly this reason; we choose Rust for the reasons in `ARCHITECTURE.md` section 2, but the point that matters here is that it is *not Python*.

This does **not** mean rewriting the project. The clean split:

| Component | Language | Fate |
|---|---|---|
| Orchestrator / scheduler / ledger / dashboard API | Python | **Keep.** Runs on one machine you control. All existing work stands. |
| Analytics and dashboard | Python + Next.js | **Keep.** Genuinely strong already. |
| Worker client on student devices | **Rust** | **New.** Small: join network, advertise GPU, run assigned layers, report. |

The worker is a much smaller program than the daemon you have already written. It has no analytics surface, no ledger, no config API, no 56 endpoints. It joins, advertises, computes, reports.

And this split is exactly what [INTELLECT-2 landed on](https://arxiv.org/html/2505.07291v1): a centralized orchestrator, deliberately, documented as a simplification. Your instinct was right; the client just should not be written in the orchestrator's language.

---

## 9. Answering your questions directly

**"Is that hard?"**
Shipping a binary: no. Making it hassle-free: yes, and it is the majority of the work. The difficulty is spread across five problems (section 2), of which two are already solved by tools you can adopt and two are non-technical.

**"Researched or not?"**
Not research. Engineering, with excellent prior art. BOINC has run this playbook since 2002, and its lesson is blunt: [friction destroys the volunteer pool](https://github.com/BOINC/boinc/discussions/6958). When LHC@home's onboarding required a community-maintained multi-version troubleshooting checklist, that was the signal it had already failed. Read Ollama's `install.sh`. It is a few hundred lines and it is the whole answer to problem 1.

**"Should we have an exe/binary that just connects and shares GPU?"**
Yes, in Phase 2. Not first. Build the CLI binary first, because an installer for a broken system is wasted work, and because you need real users before you know what the GUI must do.

**"Which direction?"**
Rust binary vendoring llama.cpp for GPU backends, Tailscale for connectivity, distributed via install script, serving its own web UI over localhost. A WebGPU page for onboarding, and a Tauri tray app only if reboot-persistence becomes the top complaint. Keep the Python orchestrator. Start code signing before you need it. Full reasoning in `ARCHITECTURE.md`.

**The thing I would most want you to take away:** you asked "is the binary hard?" and the honest answer is that the binary is the easy part of the question you asked. The hard parts are that your app looks like a cryptominer to Windows Defender, and that a laptop owner has to *want* to leave it running. Neither is fixed by better code.

---

## Sources

- [Ollama install.sh](https://github.com/ollama/ollama/blob/main/scripts/install.sh) / [Installation architecture](https://deepwiki.com/ollama/ollama/6.2-installation-and-setup)
- [Packaging projects with GPU code - pypackaging-native](https://pypackaging-native.github.io/key-issues/gpus/)
- [How Tailscale is improving NAT traversal](https://tailscale.com/blog/nat-traversal-improvements-pt-1) / [Peer Relays and DERP](https://www.sitepoint.com/tailscale-peer-relays-nat-traversal-derp/)
- [exo: automatic UDP-broadcast discovery](https://github.com/exo-explore/exo)
- [BOINC: Zero-Config Volunteer Computing proposal](https://github.com/BOINC/boinc/discussions/6958) / [Designing a Runtime System for Volunteer Computing](https://boinc.berkeley.edu/boinc_papers/api/text.doc)
- [SmartScreen reputation for Windows app developers](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/smartscreen-reputation) / [Code signing options](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/code-signing-options)
- [Win32/Coinminer false positive discussion](https://learn.microsoft.com/en-us/answers/questions/487819/why-is-my-app-being-detected-as-a-win32-coinminer)
- [Tauri vs Electron 2026 comparison](https://www.pkgpulse.com/guides/electron-vs-tauri-2026)
- [WebGPU 2026: browser GPU compute and AI inference](https://www.programming-helper.com/tech/webgpu-2026-browser-gpu-api-wgsl-ai-inference) / [AI Grid browser compute sharing](https://www.webgpu.com/showcase/browser-ai-llms-share-gpu-compute/)
- [WebLLM: A High-Performance In-Browser LLM Inference Engine](https://arxiv.org/html/2412.15803v2)
- [INTELLECT-2: centralized orchestrator design](https://arxiv.org/html/2505.07291v1)
