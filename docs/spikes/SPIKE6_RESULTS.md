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
| Two machines, two GPUs, over Wi-Fi | done, matches the baseline exactly |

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

## 5. Two machines, two GPUs, over Wi-Fi

Node A (192.168.10.123) held the embedding and layers [0:15]; node B (192.168.10.22) held
[15:30], the norm and the head. Both RTX 3060 Laptop, both torch 2.13.0+cu126, real Wi-Fi.

```
loss 1.089517 -> 0.262929 over 24 steps in 14.9 s
2.36 MB per step across the wire
[PASS] matches spike6-result-solo.json: max |diff| 0.000e+00 (0.00e+00 relative)
```

**Exactly the solo curve, to every digit.**

| | solo, 1 GPU | stage A | stage B |
|---|---|---|---|
| Wall, 24 steps | 17.2 s | 14.9 s | 14.9 s |
| Peak VRAM | 1535.6 MB | 691.4 MB | 984.5 MB |
| First loss | 1.089517 | 1.089517 | 1.089517 |
| Last loss | 0.262929 | 0.262929 | 0.262929 |

Step time: 2012 ms for step 0, then a median of **549 ms** (min 488).

### The distributed run being faster is not a speedup

It is tempting to read 14.9 s against 17.2 s as parallelism. It is not.
There is one microbatch in flight, so the two GPUs work in sequence and the total layer-work is
unchanged; adding a network hop can only cost time.

The explanation is contention. Node A's card was shared with another process holding 2.4 GB, and
node B's was idle, so moving half the layers onto B moved them onto a faster GPU.
**Real pipeline speedup needs microbatching**, so that stage A works on batch *k+1* while stage B
works on *k*. That is the `(p-1)/(m+p-1)` bubble term, and nothing here exercises it.

### Both ends carry the embedding, and the memory shows it

691.4 + 984.5 = 1676 MB against solo's 1536 MB. The split costs *more* total memory, not less,
because the embedding table is tied: node A needs it to embed and node B needs it as the output
head, so both hold a copy.
Spike 5 predicted exactly this and charged it to both end stages. Here it is on two machines.

What the split does buy is the **per-machine** figure, which is what actually decides whether a
laptop can join: no node exceeded 985 MB for a model that needs 1536 MB undivided.

### What this does and does not say about D14

D14 exists because two machines might not agree. These two agreed bit for bit, which is a
stronger result than the tolerance D14 provisions for.

It should not be over-read. Both nodes run **the same GPU model and the same torch build**, so
they run the same kernels; agreement is close to expected. The open question D14 was written for
is heterogeneous hardware, and this run says nothing about it.
The next useful measurement is a peer with a different GPU, not another 3060.

## 6. Three things that broke, and what each was

None of these were in the training code. All three are the kind of thing only a real two-machine
run surfaces.

**A connect timeout became a data timeout.** `socket.create_connection(..., timeout=30)` leaves
that timeout on the socket, so it then applied to every `recv`. Node A's first CUDA op took
longer than 30 s while cuBLAS and cuDNN paged in from a slow external disk, so node B gave up
mid-step and node A died on a broken pipe. A connect deadline is not a data deadline; deciding a
peer is gone is D13's detector's job, not a leftover from how we dialled.
Both stages now warm up with a tiny forward *before* the peer is waiting on them.

**The wrong node was listening.** Node B was bound to a port its own firewall dropped, while node
A's inbound was open the whole time. Ping answered and the port did not, which is conclusive:
client isolation drops layer 2, so a reachable host with an unreachable listening port is a
firewall, not the AP. Spike 1 spent real time on that same distinction.

The fix generalises, and it is D16 arriving from the other direction. Which half of the model a
node holds and which end of the TCP connection it is are *separate questions*. A volunteer laptop
sits behind a firewall nobody administers, so it should dial out; the Tier 1 lab machine has a
stable address and rules someone can change, so it should answer. Petals and DERP land in the
same place. `--listen` therefore belongs to whichever node is the anchor, not to a fixed stage,
and no firewall rule was needed on the volunteer's machine at all.

**The runtime disappeared mid-session.** Node A's external drive unmounted, taking torch,
transformers and the weights with it. The device was still attached and remounting fixed it, but a
worker whose runtime lives on removable media can lose it without warning, and `doctor` checking
once at startup does not cover that.

Related, and worth correcting: that drive is **exFAT**, not NTFS as `SPIKE3_RESULTS.md` says. The
conclusion there is unaffected, since exFAT has no symlinks either, but the name was wrong.

## 7. What is left

- **A peer with a different GPU.** The only way to make D14's tolerance a measured number rather
  than a provision.
- **Microbatching**, without which there is no pipeline overlap and no real speedup.
- **More than two stages**, and more than one data-parallel group, which is where DiLoCo's outer
  optimiser starts to matter.
