# Spike 4 Results — Hybrid Topology (G groups x P stages + DiLoCo)

**Question:** does D6's topology actually converge? G data-parallel groups, each a P-stage
pipeline, synchronised across groups by DiLoCo rather than every step.

**Answer: yes.** 4 processes, 2 groups x 2 stages, converged from chance to ~0 with 15x less
coordination than per-step synchronisation.

---

## 1. Result

```
  torch 2.13.0+cpu | 2 groups x 2 stages = 4 processes
  4 layers, hidden 128 | 120 steps, outer sync every 15
  each group trains on its OWN data shard (true data parallelism)

  baseline : 5.7241 -> 0.0391   (mean of last 12)
  hybrid   : 5.7241 -> 0.0000   (mean of last 12)
  gap      : 0.0391 absolute (0.68% of the distance travelled)
  outer syncs: 8 in 120 steps (15x less coordination than per-step)
  wall time  : 4.6s

  PASS
```

Both runs start at 5.72, which is `ln(256)` — exactly chance for a 256-token vocabulary — and both
reach effectively zero. The hybrid tracks the baseline to within 0.68% of the distance travelled.

---

## 2. Two caveats, so the result is not oversold

**It is not bit-exact, and must not be.** Every earlier spike demanded bit-exactness. This one
cannot: DiLoCo deliberately lets groups diverge between syncs and pulls them back with an outer
Nesterov step. Demanding exactness would be demanding the algorithm not work. The criterion here is
convergence plus tracking, which is a weaker and more appropriate claim.

**The hybrid appears to converge faster, and that is an artefact.** It reaches 0.0000 against the
baseline's 0.0391. But the hybrid performs **G optimizer steps per reported step** (one per group)
against the baseline's one. It is doing more work per x-axis unit. This is not evidence that DiLoCo
beats single-process training, and should not be reported as such.

---

## 3. A test-design bug worth recording

The first run reported `converged=False` with both runs flat at ~5.7.

The cause was in the test, not the system: targets were `torch.randint(...)`, i.e. **random labels**.
There is no function from input to a random label, so neither run could do better than chance, and
`ln(256) = 5.545` is exactly where both sat.

Fixed by making the target a deterministic function of the input, `(ids + 1) % VOCAB`. Both runs
then converged.

The lesson generalises to the real system: **a convergence test on an unlearnable task measures
nothing, and looks like a failure of whatever you happen to be testing.** When the distributed
trainer is built, its smoke test needs a task with a known-achievable loss.

---

## 4. What the implementation does

**Within a group** — pipeline parallelism. Stage 0 holds embedding + blocks[0:2], stage 1 holds
blocks[2:4] + norm + head. Activations forward, gradients back, over local sockets with the same
length-prefixed framing as Spikes 2b and 3. Spike 2 already proved this exact, so it is machinery
here rather than the question.

**Across groups** — DiLoCo. Each group trains on its **own disjoint data shard** with a local AdamW
inner optimizer. Every H steps:

```
pseudo_gradient = mean over groups of (outer_params - local_params)
outer_momentum  = 0.9 * outer_momentum + pseudo_gradient
outer_params    = outer_params - (0.7 * outer_momentum + 0.3 * pseudo_gradient)
broadcast outer_params to every group
```

**One detail that matters:** when DiLoCo overwrites a group's weights, that group's inner AdamW
moment estimates describe a trajectory that no longer exists. The implementation clears the
optimizer state on `set_params`. Leaving stale moments in place would apply momentum from a
discarded path.

---

## 5. Why this ran on one machine

Four processes, all local. That is deliberate, and the same reasoning as Spike 2.

The new thing being tested is **DiLoCo convergence**, which is a numerical property. It does not
depend on whether the sockets cross a network. The pipeline boundary was already proven exact both
locally (Spike 2) and over Wi-Fi (Spike 2b), and Spike 1 measured the transport.

Running it across two machines first would have added network variables to a convergence question,
so a failure could have been the algorithm or the link with no way to tell which. Same discipline
that made Spike 2 CPU-only.

**The cross-machine version is worth doing** as a follow-up, because it would surface the real
coordination cost: an outer sync broadcasts full parameters to every group, which is a bandwidth
burst rather than a 65 KB activation. Given Spike 1 measured 8.4-26.6 MB/s, that burst is the thing
to measure before choosing H in production.

---

## 6. Resource cost

4 CPU torch processes at ~210 MiB RSS each = ~840 MiB, on a machine with 15 GB free and 12 cores.
No CUDA contexts, so the ~400 MiB/process GPU overhead measured in Spike 3 does not apply.

Scaling to the D6 target of ~10 groups x 4-6 stages means 40-60 processes, which is a scheduling
and memory question for real hardware, not something this spike answers.

---

## 7. Reproducing

```bash
python scripts/spike4_hybrid_topology.py --groups 2 --stages 2 --steps 120 --sync 15
```

`--sync` is DiLoCo's H. Larger H means less coordination and more drift between groups; it is the
main knob the production scheduler will need to tune against measured link speed.
