# Spike 5: real-weight slicing

Everything built before this ran on `config.json` alone.
The profiler reads a few kilobytes of JSON, the solver turns that into stage boundaries, and
neither had ever been checked against a tensor.

This closes the loop end to end:

```
config.json -> profile_file -> solve -> slice real weights at exactly those boundaries
            -> assert the logits match the unsplit model
```

It validates `daemon/models/boundary.py` directly rather than a copy of it, so a pass here is a
statement about shipped code.

Run it with `python scripts/spike5_real_slicing.py --device cuda`.

## Setup

| | |
|---|---|
| Model | SmolLM2-135M, 30 layers, hidden 576, head_dim 64, tied embeddings |
| Weights | 269 MB `model.safetensors`, loaded as float32 |
| transformers | 5.8.1 |
| torch | 2.13.0+cu126 |
| GPU | RTX 3060 Laptop, sm86, 5.91 GB free of 6.09 GB |
| Plan | 4 stages: `[0:7] [7:14] [14:22] [22:30]` |

**19 of 19 checks passed.** Peak GPU memory for the whole run was 351.7 MB.

The `config.json` used is byte-identical to `tests/fixtures/configs/smollm2-135m.json`, so the
profiler unit tests and this spike are testing the same file.

---

## 1. The assumed module path holds on transformers 5.8.1

`uv.lock` resolves transformers **5.8.1** against a `>=4.40.0` constraint in `pyproject.toml`.
That is a major version the project had never run against, and the whole splitting design assumes
`model.model.layers`.

It holds. The spike scans for the longest `nn.ModuleList` rather than trusting the path, and finds
30 `LlamaDecoderLayer` blocks at `model.model.layers`. Python slicing on it returns a `ModuleList`,
so `layers[a:b]` is a valid shard.

This is checked by scan rather than assumption so that a future version bump surfaces here instead
of deep inside a distributed run.

## 2. The boundary contract is smaller than expected

Observed by hooking a normal forward and recording what each block is actually handed:

| Argument | Form |
|---|---|
| `hidden_states` | positional |
| `position_embeddings` | tuple of 2 tensors, `(1, 128, 64)` float32 (cos, sin) |
| `position_ids` | `(1, 128)` int64 |
| `use_cache` | `False` |

Two things stand out.

**`attention_mask` is not passed at all.**
`create_causal_mask` returns `None` for an unpadded batch, because SDPA applies causality itself.
The mask only becomes real data when a batch is padded, and then it encodes which positions are
real, which cannot be recovered downstream.
We pack samples to a fixed length rather than padding, so it stays `None`.
`boundary_kwargs` takes an optional `attention_mask` for callers that do pad.

**The rotary tensors have batch dimension 1**, not 2, for a batch of 2.
They broadcast, so their cost does not scale with batch size.

Every block in the model receives the same set, so one contract covers all stages.

### This is why `runner.py` could not have worked

`daemon/execution/runner.py` called `layers[idx](hidden)[0]`.
`position_embeddings` is required, so that call raises rather than returning a wrong answer.
It had no callers, which is the only reason it never surfaced.
It is now rewired through `daemon/models/boundary.py`.

## 3. Split and unsplit agree bit for bit

| Check | Max abs difference |
|---|---|
| Replaying the observed prologue | `0.000e+00` over 12,582,912 logits |
| Prologue rebuilt by `build_prologue()` | `0.000e+00` |
| Each stage rebuilding its own kwargs | `0.000e+00` |

Not "within tolerance". Identical.

That is expected for one device running the same kernels either way, and it is the right baseline:
any later divergence is attributable to crossing machines, not to slicing.
Spike 2b already measured the cross-machine case, which is what D14's tolerance rule exists for.

## 4. A stage needs nothing but the activation tensor

This is the finding that matters most for the wire protocol.

A peer receiving a `(batch, seq, hidden)` tensor can reconstruct the entire contract from it:
the sequence length is `hidden.shape[1]`, positions are `arange(seq)`, and the rotary module is
part of every shard.
Rebuilding gives logits identical to the unsplit model.

So **no metadata has to travel alongside an activation**.
The alternative, shipping cos/sin tables each microbatch, would have added
`2 x seq x head_dim x 4` bytes per hop for values the receiver can compute locally in microseconds.
On the Wi-Fi measured in Spike 1 that is not free.

The one exception is padding, as above.

## 5. The profiler's predictions were exact, not approximate

| Quantity | Predicted from JSON | Measured on weights |
|---|---|---|
| Per-layer bytes | 14.16 MB | 14.16 MB (1.0000x) |
| Embedding table | 113.25 MB | 113.25 MB |
| Whole model | 134.5M params | 134.5M params |

Per-stage weight residency, against the solver's own assignment:

| Stage | Predicted | Real |
|---|---|---|
| `lab0[0:7]` | 212.37 MB | 212.37 MB |
| `lab1[7:14]` | 99.12 MB | 99.12 MB |
| `lab2[14:22]` | 113.28 MB | 113.28 MB |
| `lab3[22:30]` | 226.53 MB | 226.53 MB |

The two end stages are roughly twice the middle ones because both carry the embedding table:
tied weights mean the first stage needs it to embed and the last needs it as the output head.
D19 charges it to both, and the weights agree.

Tied embeddings were also confirmed on the tensors themselves rather than from the config flag:
`embed_tokens.weight` and `lm_head.weight` share a `data_ptr`.

## 6. A peer really does hold only its own stage

Every check above had the whole model resident, so none of them tested the claim the topology
solver actually rests on.

Loading stage `lab1[7:14]` alone onto the GPU:

| | |
|---|---|
| Predicted | 99.1 MB |
| Resident | 102.1 MB |
| Overhead | 3% (allocator rounding) |
| Share of full model | 19% |

## 7. Autograd crosses a real boundary exactly

Spike 2 proved this on a synthetic stack.
A real `LlamaDecoderLayer` adds residual connections, RMS norms and rotary embeddings, so it was
worth repeating on real weights.

With the boundary cut the way separate processes cut it (each stage detaches its input, and the
gradient is carried back by hand exactly as the wire would), the gradient at a parameter three
stages upstream matched the end-to-end gradient to `0.000e+00`, against a max gradient magnitude
of `2.925`.

---

## Costs observed along the way

These are not the spike's subject but they bear on D10's one-click claim.

| | |
|---|---|
| Provisioning the CUDA runtime on an external NTFS drive | ~40 minutes |
| Installed size | ~5 GB (torch plus 18 `nvidia-*` packages plus triton) |
| Cold `import torch` (CUDA build, NTFS) | 53.7 s at 5% CPU, entirely I/O wait |
| Cold `import torch` (CPU build, NTFS, for comparison) | 20.1 s at 6% CPU |

Two deployment findings:

**`/tmp` is tmpfs on most Linux desktops.**
pip unpacks each wheel before installing it, and the CUDA wheel set is several GB, so the default
spends that in RAM.
Here it put 1.8 GB into a 16 GB tmpfs with `earlyoom` running before this was caught.
`provision()` and `bootstrap_gpu_node.sh` now stage through `DSCP_HOME/tmp`.

**Triton JIT-compiles `cuda_utils.c` on first use**, which needs a C compiler and CUDA headers on
the machine.
It emitted preprocessor warnings here and succeeded.
A worker machine without a toolchain may not be so lucky, and that is worth checking in `doctor`
before it becomes a mid-run failure.

## What this does not prove

- Only a dense Llama-family model was tested. Mixtral and Gemma 3 are profiled but unsliced.
- One device. Cross-machine numerics are Spike 2b's subject, not this one.
- float32 only. bfloat16 and 4-bit bases are untested against a split.
- No LoRA adapters yet, so the D2 ownership split is still unexercised on real weights.
- `POST /shard` still has no callers; `runner.py` is correct now but unwired and, because the
  test image never installs the `gpu` extra, still has no automated coverage.
