# Spike 7: Mixture-of-Experts slicing

**Question.** Can an MoE model be split across laptops the way a dense one is,
or does expert routing force an all-to-all exchange the network cannot carry?

**Answer.** For LoRA fine-tuning, the question does not arise. Mixtral-8x7B
plans onto six 6 GB laptops today, at 4.40 to 5.20 GB per machine, and no token
is routed anywhere.

## Reproduce

```
HF_HOME=... python3 scripts/spikes/spike7_moe_slicing.py
```

Nothing is downloaded. The decoder is built from a `MixtralConfig` with tiny
dimensions, because the question is about the architecture rather than about any
particular checkpoint, and the planning half reads the config fixture already in
the repository.

## Why there is no all-to-all

Expert parallelism splits a layer's experts across machines, so every token has
to reach whichever machine holds its top-k experts and come back. That is an
all-to-all per layer, and Spike 1 measured the slow direction of a campus Wi-Fi
link at 9.8 MB/s. It would not work.

We do not do that, and not by cleverness. `LORA_TARGETS` is `q_proj` and
`v_proj`, which are attention. The experts are feed-forward and part of the
frozen base, and D2 is explicit that workers hold frozen base layers and never
update them. **A frozen expert never leaves the stage that holds it.** The whole
MoE block sits inside one stage's layer range, tokens are routed to experts
within that machine's own memory, and what crosses the wire is the same single
activation tensor a dense model sends.

Measured on a real `MixtralDecoderLayer` with 8 experts and top-2 routing:

| | |
|---|---|
| stage forward returns an activation | ok |
| gradient reaches the stage input | ok |
| adapters receive gradients | ok |
| no adapter touches an expert | ok |
| experts stay frozen through backward | ok, 8 tensors |
| router stays frozen through backward | ok |
| trainable fraction | 0.205% |

The router being frozen matters more than it looks. Mixtral's auxiliary
load-balancing loss exists to stop routing collapsing onto a few experts during
training. With the router frozen there is nothing to collapse: the routing
decisions are exactly the base model's, for every step.

## What the planner already does

`profiler.py` recognises `mixtral`, `qwen2_moe`, `qwen3_moe`, `deepseek_v2` and
`deepseek_v3`, reads `num_local_experts` / `num_experts` / `n_routed_experts`,
and sizes an MoE layer as `n_experts * 3 * hidden * expert_intermediate` plus the
router. It marks those layers in `moe_layer_indices` and treats them as
indivisible, which is the property that matters: the assignment is
memory-weighted over layers, and an MoE layer is simply a much heavier layer.

Mixtral-8x7B at nf4 is 23.6 GB across 32 layers, 0.73 GB per layer:

| pool | outcome |
|---|---|
| 4 x 6 GB | refused: needs 23.62 GB, the pool offers 22.00 GB |
| 6 x 6 GB | 1G x 5P, 4.40 to 5.20 GB per machine |
| 8 x 6 GB | 1G x 5P, 4.40 to 5.20 GB per machine |

The refusal at four machines is the solver doing its job rather than a limit
worth fixing.

## What this does not show

**No MoE model has been trained end to end.** This measures the stage contract,
the adapter placement and the plan. A real run needs 23.6 GB of weights spread
over six machines, and the test bed here is two.

**Only attention targets were checked.** Adapting the experts themselves, which
some MoE fine-tuning recipes do, would put trainable parameters inside the
routed path and bring the all-to-all question straight back. That would be a
different decision, and it is not this one.
