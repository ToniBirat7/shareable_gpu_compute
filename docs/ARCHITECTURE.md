# Architecture: The Native Client Direction

Supersedes the Python-daemon-first architecture.
Read `PRIOR_ART.md` for what we are adopting, `NETWORKING.md` for transport, `FEASIBILITY_REALITY_CHECK.md` for what is physically possible.

---

## 1. What changed

The original design was a Python FastAPI daemon that every participant runs. That produced a good orchestrator and an unusable client.

The pivot: **the thing a student installs is a native binary. The thing that coordinates them stays Python.**

| Layer | Language | Status |
|---|---|---|
| Worker client, on student devices | **Rust** | New. The actual project. |
| Orchestrator, scheduler, ledger, dashboard API | **Python** (existing) | Keep. Runs on one machine we control. |
| Inference kernels | **C/C++** (llama.cpp, vendored) | Adopt. Do not write. |

This is the same split [INTELLECT-2](https://arxiv.org/html/2505.07291v1) arrived at: a deliberately centralised orchestrator with lightweight distributed workers.

---

## 2. Why not C++, given that CUDA is C++

This was the sharpest question raised, and the reasoning behind it is half right.

**The premise is correct:** CUDA is a C++ dialect. Metal shaders are C++-adjacent. Every fast GPU kernel in existence is written in one of them.

**The conclusion does not follow, because we are not writing kernels.**

llama.cpp/GGML already contains hand-tuned CUDA kernels, hand-written Metal Shading Language kernels, Vulkan, ROCm, and CPU backends, with runtime selection between them. Reimplementing any of that is years of work to arrive somewhere worse.

So the real question is not *which language talks to CUDA best*. It is:

> Which language best writes a **secure, correct, cross-platform networked daemon** that calls a C API?

Break down what the worker binary actually does, by volume of code:

| Responsibility | Share of the code |
|---|---|
| Networking, peer state, reconnection, relay fallback | ~40% |
| Job/layer state machine, failure handling, retries | ~25% |
| Packaging, updates, config, platform detection | ~15% |
| Local web UI and metrics | ~10% |
| **FFI calls into GGML** | **~10%** |

Roughly 10% of this binary touches the GPU. The other 90% is exactly the kind of code where C++'s weaknesses are most expensive and Rust's strengths are most valuable.

### The security argument, which is decisive

The worker **deserializes tensors sent by other students' machines**. That is untrusted binary input parsed by a long-running network daemon. In C++ that is the classic memory-corruption surface: a malformed safetensors header is a heap overflow away from arbitrary code execution on a classmate's laptop.

We are asking people to run this on their personal machines. Shipping a memory-unsafe network parser to do that is not a defensible choice when a safe option exists at no performance cost on this path.

### Where C++ would be right

If the novel contribution lived **inside** the inference engine, C++ would win, because you would be modifying GGML internals continuously and FFI would be pure friction. That is exactly what prima.cpp did: it forked llama.cpp to implement piped-ring parallelism and the Halda layer-assignment solver, in C++, correctly.

But prima.cpp already exists and is ahead of us there. Our contribution is the layer above: campus-scale membership, trust, connectivity through AP isolation, and onboarding. That is network and systems code.

### The decision rule

> Novel work inside the compute graph → fork llama.cpp in C++.
> Novel work in networking, trust, and orchestration → Rust calling llama.cpp over FFI.

Ours is the second. **Rust.**

### Honest comparison

| | Rust | C++ | Go |
|---|---|---|---|
| FFI to llama.cpp's C API | Clean | Native | cgo, real per-call overhead |
| Memory safety parsing peer data | **Yes** | No | Yes |
| Async networking | tokio, best-in-class | Manual or Asio | Excellent |
| QUIC library | `quinn`, mature | Fragmented | `quic-go` |
| Dependency management | cargo, works | vcpkg/conan, painful | modules, works |
| Cross-compile to 3 platforms | Good | Painful | Best |
| GUI path later | Tauri, same language | Qt, heavy | Wails, weaker |
| Speed to first working version | Medium | Slow | **Fastest** |
| Contributors you can recruit on campus | Few | Some | Few |

Go's case is real and it is speed-to-ship. It loses on two specifics: cgo overhead at an FFI boundary crossed per token, and GC pauses in a pipeline stage where a stall cascades into bubbles across every peer. Both are avoidable in Rust at the cost of a steeper learning curve.

**If you are solo, part-time, and want something running this semester, Go is the defensible pragmatic choice.** If this is a thesis or a multi-year project, Rust is the better foundation. Pick deliberately; either beats Python for the client.

---

## 3. "Auto-installs everything" - the hard limit

The goal was: one binary, installs every dependency, connects, works.

Achievable, with one exception that no amount of engineering removes.

**You cannot auto-install the NVIDIA kernel driver.** It is a kernel module. It requires root/admin, sometimes a reboot, and the user-space CUDA components cannot load it without those privileges. No bundling strategy changes this.

What that means in practice:

| Component | Bundleable? |
|---|---|
| NVIDIA **kernel driver** | **No.** Requires admin. Hard limit. |
| CUDA runtime, cuBLAS | **Yes.** Ship them, no admin needed, if a driver exists. |
| Metal | **Nothing to do.** Ships with macOS. |
| Vulkan loader | Usually present; bundleable |
| GGML backends | Yes, compiled into the binary |
| Model weights | Yes, fetch on first use |

This is less bad than it sounds. **Our target user has a gaming laptop, which means a driver is already installed** because they play games. The realistic failure mode is a stale driver, not a missing one.

So the honest promise is not "auto-installs everything". It is:

> **One binary. Everything bundled except the GPU driver, which you already have. If you don't, we tell you exactly what to install, in one sentence.**

That is achievable and worth building. Detect driver presence and version at startup, degrade to Vulkan then CPU rather than failing, and never show a stack trace to a student.

---

## 4. Runtime: vendor llama.cpp

Use llama.cpp/GGML as the compute engine, statically linked.

**Why not MLX for Macs**, despite MLX being 15-25% faster on Apple Silicon: MLX is macOS-only. Maintaining two engines to gain 20% on half the fleet is the wrong trade for a project whose entire premise is heterogeneity. llama.cpp's Metal backend is hand-tuned MSL and fast enough. Revisit only if Mac performance becomes the binding constraint.

**Consequence to accept consciously:** llama.cpp gives inference, not a training-capable autograd graph. This commits us to **inference first**. Distributed QLoRA fine-tuning (Tier 2 in the feasibility doc) needs a training-capable backend, which realistically means PyTorch, which means Python, which means a worse install story. That is a later fork in the road, and it should be taken only after Tier 1 works.

---

## 5. UI: serve it from the binary

Not Electron. Not Tauri. Not initially.

**The binary serves a local web UI on `127.0.0.1`.** Ollama and exo both do this, and exo's is at `localhost:52415`.

| Approach | Bundle cost | Verdict |
|---|---|---|
| **Local web server in the binary** | ~0 MB | **This.** Browser is the UI. |
| Tauri | ~3 MB | Later, if a tray icon becomes essential |
| Electron | ~85 MB | No |

The existing Next.js dashboard can be built to static files and embedded in the Rust binary with `rust-embed`. One binary, real UI, no framework, no extra signing surface.

Add a Tauri tray app only when "it must survive reboot and show a tray icon" becomes the top complaint. At that point Tauri is the answer, and it is Rust, so the language choice already accommodates it.

---

## 6. Target architecture

```
                       ORCHESTRATOR  (Python, one machine, existing code)
                       - membership, scheduling, layer assignment
                       - ledger, credits, analytics
                       - dashboard API
                              |
                    control plane: QUIC
                              |
        +---------------------+---------------------+
        |                     |                     |
    WORKER (Rust)         WORKER (Rust)         WORKER (Rust)
    RTX 3060 laptop       M2 MacBook Air        RTX 4070 desktop
    layers 0-7            layers 8-15           layers 16-23
        |                     |                     |
        +---- data plane: TCP (QUIC behind a trait) + safetensors ----+
                     activation tensors, layer to layer
```

Each worker is: join mesh → advertise capability → receive layer assignment → mmap its shard → run forward pass on its range → hand the activation to the next stage → report.

No ledger, no analytics, no 56 endpoints. Those live in the orchestrator. The worker is deliberately small.

---

## 7. Complexity, honestly

Solo, part-time. Multiply by 1.5-2 if you are also taking classes.

| Component | Effort | Risk |
|---|---|---|
| Tier 0 network validation (AP isolation test) | **Days** | None. Do this first. |
| Rust worker skeleton: config, state machine, orchestrator protocol | 3-4 weeks | Low |
| llama.cpp FFI + layer-range execution | 4-6 weeks | **High.** Slicing a GGUF into layer ranges across processes is the real technical work. |
| Transport: TCP data plane + QUIC control plane | 3-4 weeks | Medium |
| Connectivity: require Tailscale | **2 days** | None |
| Connectivity: embedded mesh + relay | 6-8 weeks | High. Defer. |
| Orchestrator adaptation (existing Python) | 2-3 weeks | Low. Most of it exists. |
| Packaging, signing, notarization, 3 platforms | 3-4 weeks + ongoing tail | Medium. Start early; reputation accrues over months. |
| Embedded web UI | 1-2 weeks | Low |
| **Working 3-node campus pilot** | **4-6 months** | |
| **Something a stranger installs successfully** | **9-12 months** | |

The single highest-risk item is llama.cpp layer-range execution. Everything else is known work. **Spike that first**, before committing to any of the surrounding architecture: get two processes on one machine to run layers 0-7 and 8-15 of a real GGUF and produce correct output. If that spike fails or takes two months, the whole plan changes.

Cost that is not effort: ~$99/yr Apple Developer, ~$10/mo Windows signing (or free via SignPath for OSS), ~$5/mo VPS if self-hosting a relay.

---

## 8. What happens to the existing Python code

Nothing is thrown away, but the framing changes.

**Keep and reuse:** `daemon/scheduler/` (allocation, peer tracking), `daemon/accounting/ledger.py`, `daemon/api/server.py` as the orchestrator API, the Next.js dashboard, and the test suite around all of it. This becomes the orchestrator, which is a legitimate and necessary component.

**Becomes reference, not product:** `daemon/execution/runner.py` and `POST /shard`. The *shape* is right, and it is the one part of the codebase built on the correct principle (distribute at layer boundaries, per the rCUDA rule). The implementation is superseded by the Rust worker.

**Delete when the worker exists:** `src/` (pre-migration skeleton), the conda/WSL setup scripts, `shared_training_test.py`.

**Known-stale, already flagged:** `runner.py` still base64-encodes tensors (33% waste), `allocate_layers()` sorts on VRAM only and ignores latency, `POST /shard` has zero callers, and the `gpu` extra pins transformers 5.8.1 against a `>=4.40` constraint with layer-call code that predates the current API.

---

## 9. Answers to the questions asked

**Why not C++, since CUDA is C++?** Because we are not writing CUDA. ~90% of the worker is networking and state machines, and it parses untrusted input from peers. Rust wins there at no cost on the 10% that touches the GPU. C++ would be right if we were forking GGML internals, which prima.cpp already did better than we would.

**Can one binary auto-install everything?** Everything except the NVIDIA kernel driver, which needs admin and cannot be bundled by anyone. Our users have one already because they game. Detect, degrade, and explain clearly.

**What about the UI?** Serve it from the binary over localhost and let the browser render it. Zero bundle cost. Tauri later if a tray icon becomes essential.

**QUIC and HTTP/3?** QUIC for the control plane, chiefly for connection migration when laptops roam between access points. TCP for bulk tensors until measurement says otherwise, because macOS lacks UDP GSO and QUIC costs 2-4x CPU per byte. Not HTTP/3: HTTP semantics are overhead on a tensor path. Details in `NETWORKING.md`.

**What is the complexity?** 4-6 months to a working campus pilot, 9-12 to something a stranger can install, solo and part-time. The dominant risk is layer-range execution against llama.cpp. Spike it before anything else.

**Is Python wrong?** For the client, yes. For the orchestrator, no. Keep it there.
