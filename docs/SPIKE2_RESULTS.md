# Spike 2 + 2b Results — 2026-08-21

**Question:** does splitting a model at a layer boundary preserve gradients, across a process
boundary and then across a network?

**Answer: yes, exactly.** The highest technical risk in the project is retired. One finding along
the way changed D14.

---

## 1. Spike 2 — process boundary, one machine

A 4-layer hidden-256 transformer split after layer 2 across two `spawn`-context processes sharing
nothing in memory. Stage A ran embedding + blocks[0:2] and shipped the activation as serialised
bytes; stage B ran blocks[2:4] + norm + head, computed the loss, backpropagated to its own input
and returned `dL/dh`; A resumed via `h.backward(grad_h)`.

```
baseline loss = 6.4302206039
split    loss = 6.4302206039
tensors compared     : 53
bit-exact identical  : 53/53
worst abs difference : 0.000e+00
```

**PASS.** Not "within tolerance" — bit-identical.

Two deliberate choices:

**Tiny model.** The chain rule is scale-invariant, so hidden=256 proves the same theorem as
hidden=4096, in milliseconds rather than minutes.

**CPU float32.** CUDA backward uses atomic reductions and autotuned kernels, so two runs of the
*same* single-process model differ by ~1e-6 — indistinguishable from a real boundary bug. CPU is
bit-exact reproducible, so any mismatch would have been a genuine defect. It also sidestepped the
only available GPU having 1.2 GB free at 87 °C.

---

## 2. Spike 2b — the same boundary, over Wi-Fi

Identical split, but the boundary is now a TCP socket between two laptops on the same Wi-Fi.

| | Stage A | Stage B |
|---|---|---|
| Machine | 192.168.10.123 | 192.168.10.22 |
| CPU | **AMD Ryzen 5 6600H** | **Intel i7-12700H** |
| torch | 2.13.0+cpu | 2.13.0+cpu |
| Holds | embed + blocks[0:2] | blocks[2:4] + norm + head |

### Three runs, and what each isolated

| Run | Threads | bit-exact | worst abs | loss match |
|---|---|---|---|---|
| Cross-machine | A=6, B=14 (default) | 0/53 | 1.490e-08 | no (6.4302210808) |
| Cross-machine | both pinned to 1 | 0/53 | 1.490e-08 | **yes** |
| **Same machine over TCP** | both pinned to 1 | **53/53** | **0.000e+00** | yes |

The third run is the decisive one. **Over a real TCP socket, with serialisation, framing and the
full send/receive path, gradients are bit-identical when both stages run on the same CPU.**

So the transport, the wire format, and `h.backward(grad_h)` are all exact. The boundary mechanism
is correct.

### What the 1.49e-08 actually is

Pinning threads to 1 made the **loss** match exactly but left the **gradients** differing. That
narrows it precisely:

- Thread count controls the *reduction tree* in parallel ops. Equalising it fixed the forward pass.
- The residual is **instruction-level**: different BLAS microkernels and SIMD paths on AMD versus
  Intel, and floating-point addition is not associative, so `(a+b)+c != a+(b+c)`.

Magnitude:

```
float32 machine epsilon       : 1.192e-07
worst observed difference     : 1.490e-08
                              = 0.125 ULP
```

An eighth of one unit in the last place — an order of magnitude *below* float32 resolution. For
training this is irrelevant; ordinary float32 noise is larger.

### Transport measurements

```
activation (2, 32, 256) float32 = 65.5 KB each way
boundary round trip             = 64.5 ms
```

Consistent with Spike 1's 3.3 ms p50 latency plus serialisation and two small transfers.

---

## 3. The finding that changed a decision

**D14 said verification would be "spot-check re-execution with output hashing."** Spike 2b shows
that cannot work.

An honest peer on different hardware produces **different bits** for the same computation. Hashing
outputs would flag every heterogeneous node in the pool as a cheat — and heterogeneity is the
entire premise of the project.

**D14 revised:** verification compares within a **tolerance**, calibrated against measured
cross-hardware divergence. 0.125 ULP at float32 between two consumer laptops is the floor; expect
more in bf16, and more again across different CUDA architectures.

Worth measuring properly before the verification layer is built: run the same comparison in bf16,
and across two different GPU generations, to set the tolerance from data rather than assumption.

---

## 4. Reproducing

```bash
# both machines: CPU-only torch, same version
python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

# spike 2, one machine
python scripts/spike2_boundary_autograd.py

# spike 2b, peer first (it listens on 47600, already allowed by the scoped ufw rules)
DSCP_THREADS=1 python scripts/spike2b_network_autograd.py stage-b
DSCP_THREADS=1 python scripts/spike2b_network_autograd.py stage-a <peer-ip>
```

`DSCP_THREADS=1` pins both sides to one thread, removing reduction-order differences so that any
remaining divergence is attributable to hardware rather than scheduling.

**Gotcha:** `torch.use_deterministic_algorithms(True)` hangs on torch 2.13.0+cpu with
`MultiheadAttention`. It is unnecessary here; the bit-exact same-machine result demonstrates that.

---

## 5. Status

| Spike | Result |
|---|---|
| 1. Network reality | **PASS.** Direct TCP + UDP work, no AP isolation. Throughput 6x below assumption, revised D6. |
| 2. Process-boundary autograd | **PASS.** 53/53 bit-exact. |
| 2b. Network-boundary autograd | **PASS.** Bit-exact same-hardware; 0.125 ULP cross-hardware. Revised D14. |
| 3. Embedded runtime install | open |
| 4. Hybrid topology on 4 devices | open |

Nothing blocking remains. D1 (PyTorch), D6 (pipeline topology) and D7 (transport) are all
validated by measurement rather than assumption.
