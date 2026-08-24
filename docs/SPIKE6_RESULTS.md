# Spike 6: distributed LoRA, in parts

Spike 5 proved a split forward and backward are exact on one device.
This trains a real model with the halves genuinely separated, over a socket, with LoRA adapters
over a frozen base (D2).

    node A (submitter)   embedding + layers [0:15]      holds the data
    node B               layers [15:30] + norm + head   computes the loss

Per step exactly two tensors cross:

    A -> B   the activation at the cut
    B -> A   the gradient of the loss with respect to that activation

**Labels never travel.** Both nodes derive the identical batch from a shared seed, so B scores
data it was never sent.
That is not a saving, it is D12: the submitter's raw data stays on the submitter.

Three things are done and one remains.

| | Status |
|---|---|
| Solo baseline on one GPU | done |
| Two processes over a socket, CPU, loopback | done, matches the baseline exactly |
| The wire format underneath it | done, `daemon/net/wire.py`, 15 tests |
| Two machines, two GPUs, over Wi-Fi | **pending, blocked only on GPU availability** |

---

## 1. Solo baseline

One process, both halves, cut at layer 15 and rejoined exactly where the network would cut it.
This is the reference a distributed run has to reproduce.

| | |
|---|---|
| Model | SmolLM2-135M, 30 layers, float32 |
| Trainable | 460.8K LoRA params (r=8, alpha=16, q_proj and v_proj) over a frozen 134.5M base |
| Steps | 24, batch 2, seq 256 |
| Loss | 1.089517 -> 0.262929, decreasing on 20 of 23 steps |
| Wall | 17.2 s on an RTX 3060 Laptop |
| Peak VRAM | 1535.6 MB |

## 2. The distributed run reproduces it exactly

Two separate processes, real sockets, over loopback on CPU:

```
STAGE B ready on :47600  layers[15:30] + norm + head   230.4K trainable params
STAGE A connected to 127.0.0.1:47600  embedding + layers[0:15]  230.4K trainable params

loss 1.089506 -> 0.836397 over 8 steps
[PASS] matches spike6-result-solo-cpu.json: max |diff| 0.000e+00 (0.00e+00 relative)
```

**Zero, not "within tolerance".**
The optimiser is split in two, each stage stepping only its own adapters, and the result is
bit-identical to one optimiser over all of them.
That follows from Adam being per-parameter, but it is the kind of thing worth measuring rather
than asserting.

CPU was used deliberately: the GPU was busy, and the protocol is device-independent, so
correctness could be settled without one.
That is why `--device` exists.

### Why the adapters had to be seeded by layer index

Node B initialises layer 20's adapter knowing nothing about layers 0 to 19.
A global RNG stream would therefore give it different weights than the solo run, where all 30
layers are built in order, and no distributed run could ever match the baseline.

The first version seeded with `hash(name)`.
`PYTHONHASHSEED` is randomised per process, so the two nodes would have disagreed on every
adapter. Caught before the first run, but only because the baseline comparison existed to make it
findable at all.

## 3. What actually crosses the wire

| | |
|---|---|
| Per step, per direction | 1.180 MB |
| Raw activation, (2, 256, 576) fp32 | 1.180 MB |

The framing costs 9 bytes plus a safetensors header, which does not show at three decimal places.

The same activation base64-encoded inside a JSON body is **1.573 MB, or 33.3% more**.
That is the number behind CLAUDE.md's note about `runner.py`, and it is not fixable in place: a
JSON body cannot carry raw bytes. It is the reason D7 puts the data plane on a socket.

### Projected onto the Wi-Fi Spike 1 measured

Spike 1 found 26.6 MB/s one way and 9.8 MB/s the other between these two laptops.

| | |
|---|---|
| A -> B activation, at 26.6 MB/s | 44 ms |
| B -> A gradient, at 9.8 MB/s | 120 ms |
| Network per step | **165 ms** |
| GPU compute per step, whole model | 717 ms |
| Split across two GPUs, each half | ~358 ms |
| Compute-to-communication margin | **2.2x** |

2.2x sits inside the 2.3x-to-1.0x band Spike 1 collapsed the estimate to, which is a consistency
check on both measurements rather than a new claim.
It is also why D6 targets 4-6 stages instead of 10: at this margin, more hops stop hiding behind
compute.

The asymmetry matters more than the total. The slow direction carries the gradient, and it costs
nearly three times the fast direction, so **which peer sits at which end of the cut is not
arbitrary**.

## 4. The wire format

Three spikes had each grown their own copy of the same length-prefixed framing, and only the most
recent bounded the length field.
The other two would allocate whatever a peer announced. Peers are other people's laptops.

`daemon/net/wire.py` is now the single copy: 8-byte length, 1-byte kind, payload; the length is
checked before anything is allocated; payloads are safetensors rather than `torch.save`, because
`weights_only=True` narrows pickle without making it a format worth exposing to a peer.

Torch is imported inside the tensor functions so the framing half stays testable without it, which
matters because the test image never installs the `gpu` extra.
The 15 tests cover dribbled reads, frame boundaries, truncated headers, unknown kinds, and that
the size check precedes allocation.

One constraint was found by deadlocking on it: `sendall` blocks once the socket buffer fills, so an
activation-sized frame only completes if the peer is reading.
The stage protocol guarantees that by being two processes taking turns.
A single process over a socketpair does not, which is exactly how it was found.

## 5. What is left

The two-node run over Wi-Fi. Node B is provisioned and verified (torch 2.13.0+cu126,
transformers 5.8.1, sm86, 5.91 GB free) and the stage code is synced to it by
`scripts/sync_node_b.sh`. TCP 47600 is open in both directions, tested by listening on each end
rather than by reading firewall rules.

What that run adds over what is already proven is narrow, and worth stating so the result is not
oversold:

- two *different* GPUs rather than one, so kernels may schedule differently. This is the first
  measurement that can move D14's tolerance.
- real Wi-Fi instead of loopback, so the 165 ms projection above becomes a measurement.
- two machines whose clocks, thermals and background load are independent.

Everything else, the protocol, the framing, the boundary reconstruction, the gradient hand-back and
the split optimiser, is already settled.
