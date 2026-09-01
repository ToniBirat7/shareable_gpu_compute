"""Does a second data-parallel group actually buy anything? (#31)

The issue's done-when: *two groups training different shards converge to
something better than one group*. This is that measurement, on CPU, against the
shipped `daemon.models.diloco` rather than a second implementation of it - the
groups here really do serialise to safetensors, average through `apply`, and
load the result back.

Three arms, because two would not settle it:

1. **one group** over the whole corpus,
2. **two groups, no sync** - the status quo - where each trains its own half and
   `#12` picks one adapter to ship,
3. **two groups with outer sync**, where the halves are averaged every H steps.

Arm 2 is what makes this worth running. `corpus.shard()` already splits by
group, so before #31 a G=2 job trained on half the corpus and threw the other
half away; it has to come out *worse* than arm 1, or the thing being fixed was
not a problem.

## The problem has to be data-limited, and the first version was not

The first attempt used 256 i.i.d. samples to fit a 16x16 linear map. Nothing
could beat one group there and nothing should have: 256 samples over-determine
256 parameters, so the second group's half taught nothing that the first half
had not already said. Two unsynced groups even came out *ahead* of one at longer
step counts, which is the giveaway - each was simply cycling its half more
times, and on noiseless over-determined data that costs nothing.

So the corpus here is small and the labels are noisy. That is the regime where
more data is worth something, and it is the regime a student fine-tuning on
their own dataset is actually in. Averaging two groups' updates halves the
gradient variance, and the clean held-out set is where that shows up.

Synthetic and linear, deliberately: a small language model on CPU converges too
noisily in the seconds a unit test may take, and a noisy measure of "better" is
not a measure. What is under test is the optimisation. The architecture is
`test_architectures.py`'s job.
"""

from __future__ import annotations

import math
from array import array

import pytest

torch = pytest.importorskip("torch", reason="run with ./scripts/ops/test.sh --torch")

from daemon.models import diloco  # noqa: E402
from daemon.models.adapter import Tensor, read, write  # noqa: E402

DIM = 32
RANK = 4
STEPS = 200
SYNC_EVERY = 10
BATCH = 4
# Small and noisy on purpose - see the module docstring. 64 samples against
# DIM*RANK*2 = 256 adapter parameters is genuinely data-limited.
CORPUS = 64
NOISE = 0.6


def key(ab: str) -> str:
    """PEFT's convention, which is what `diloco` keys on."""
    return f"base_model.model.model.layers.0.self_attn.q_proj.lora_{ab}.weight"


class Group:
    """One data-parallel group: a frozen base, a LoRA pair, its own optimiser.

    Stands in for a whole pipeline. What crosses between groups is the adapter
    and nothing else, so how many stages a group has does not change the
    arithmetic - only how many files it arrives in, which `test_diloco.py`
    covers directly.
    """

    def __init__(self, base: torch.Tensor, seed: int, lr: float = 0.02):
        gen = torch.Generator().manual_seed(seed)
        self.base = base
        # As the trainer initialises them: A random, B zero, so the adapter
        # starts as a no-op and the run begins from the base model.
        self.a = (torch.randn(RANK, DIM, generator=gen) * 0.02).requires_grad_(True)
        self.b = torch.zeros(DIM, RANK, requires_grad=True)
        self.opt = torch.optim.AdamW([self.a, self.b], lr=lr)

    def out(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.base.T + (x @ self.a.T) @ self.b.T

    def step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(self.out(x), y)
        loss.backward()
        self.opt.step()
        return float(loss.detach())

    # ── the two halves of a sync, in the form the real path uses ──

    def dump(self) -> bytes:
        """This group's adapter, as the safetensors bytes a stage uploads."""
        return write([
            Tensor(
                name=key(name), dtype="F32", shape=tuple(t.shape),
                data=diloco.from_floats(
                    array("f", t.detach().flatten().tolist()), "F32"
                ),
            )
            for name, t in (("A", self.a), ("B", self.b))
        ])

    def load(self, blob: bytes) -> None:
        """Take the averaged weights back, and reset the optimiser.

        The reset is easy to leave out and hard to see the effect of. The outer
        step replaces the weights, so Adam's moments are moments for parameters
        that no longer exist - a velocity measured along the pre-sync
        trajectory, applied to weights that just jumped.
        """
        got = {t.name: t for t in read(blob)[0]}
        with torch.no_grad():
            for name, t in (("A", self.a), ("B", self.b)):
                tensor = got[key(name)]
                values = list(diloco.to_floats(tensor.data, tensor.dtype))
                t.copy_(torch.tensor(values).reshape(t.shape))
        self.opt.state.clear()


@pytest.fixture(scope="module")
def problem():
    """A rank-limited target the adapter can represent exactly, learned from few
    noisy samples and judged on many clean ones."""
    gen = torch.Generator().manual_seed(7)
    base = torch.randn(DIM, DIM, generator=gen) * 0.1
    ta = torch.randn(RANK, DIM, generator=gen) * 0.3
    tb = torch.randn(DIM, RANK, generator=gen) * 0.3

    def clean(x: torch.Tensor) -> torch.Tensor:
        return x @ base.T + (x @ ta.T) @ tb.T

    xs = torch.randn(CORPUS, DIM, generator=gen)
    ys = clean(xs) + torch.randn(CORPUS, DIM, generator=gen) * NOISE
    hx = torch.randn(1024, DIM, generator=gen)
    return base, xs, ys, hx, clean(hx)


def held_out(group: Group, hx: torch.Tensor, hy: torch.Tensor) -> float:
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(group.out(hx), hy))


def picks(n: int, steps: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        yield torch.randint(0, n, (BATCH,), generator=gen)


def run(problem, *, groups: int, sync: bool, steps: int = STEPS) -> float:
    """Train `groups` groups on their own shards, optionally averaging.

    Without sync the answer is group 0's adapter, which is what `#12`'s
    `assemble_from` picks and therefore what a G>1 job shipped before this.
    """
    base, xs, ys, hx, hy = problem
    gs = [Group(base, seed=1 + i) for i in range(groups)]
    # Every group gets every `groups`-th row, exactly as `corpus.shard` slices
    # the real corpus.
    shards = [torch.arange(i, CORPUS, groups) for i in range(groups)]
    streams = [picks(len(shards[i]), steps, 100 + i) for i in range(groups)]

    blob, momentum = b"", b""
    for step in range(steps):
        for i, g in enumerate(gs):
            rows = shards[i][next(streams[i])]
            g.step(xs[rows], ys[rows])
        if not sync or (step + 1) % SYNC_EVERY or step + 1 >= steps:
            continue
        contributions = {i: [g.dump()] for i, g in enumerate(gs)}
        if not blob:
            blob = diloco.seed(contributions)
        else:
            update, momentum = diloco.apply(blob, momentum, contributions)
            blob = update.blob
        for g in gs:
            g.load(blob)

    if sync and blob:
        # The artefact is the global weights, not any one group's copy.
        gs[0].load(blob)
    return held_out(gs[0], hx, hy)


@pytest.fixture(scope="module")
def results(problem):
    return {
        "one": run(problem, groups=1, sync=False),
        "two_unsynced": run(problem, groups=2, sync=False),
        "two_synced": run(problem, groups=2, sync=True),
        "four_synced": run(problem, groups=4, sync=True),
    }


# ────────────────────────── the measurement ──────────────────────────


def test_all_the_arms_actually_learn(results, problem):
    """Guard against the whole comparison being between broken runs. If none of
    them moved, every ordering below would hold for no reason."""
    base, _, _, hx, hy = problem
    start = held_out(Group(base, seed=1), hx, hy)
    for name, value in results.items():
        assert math.isfinite(value), name
        assert value < start * 0.5, f"{name} did not learn ({value} vs {start} at init)"


def test_two_groups_without_sync_are_worse_than_one(results):
    """The status quo, and the reason #31 is not a nice-to-have.

    `corpus.shard()` splits the corpus by group and the trainer calls it, so a
    G=2 job trains group 0 on half the data - and `#12` ships group 0's adapter.
    The other half was not duplicated, it was discarded.
    """
    assert results["two_unsynced"] > results["one"], (
        "two unsynced groups came out no worse than one, which would mean the "
        "corpus is not data-limited and this test cannot measure what it claims"
    )


def test_syncing_recovers_what_the_second_group_learned(results):
    assert results["two_synced"] < results["two_unsynced"]


def test_two_synced_groups_beat_one_group(results):
    """The issue's done-when, stated as it was written."""
    assert results["two_synced"] < results["one"], (
        f"two synced groups ({results['two_synced']:.6f}) did not beat one "
        f"({results['one']:.6f})"
    )


def test_more_groups_keep_helping(results):
    """D6's actual claim. Two groups beating one could be a fluke of this seed;
    a monotone trend to four is the shape data parallelism should have, and it
    is what says the second machine was not a one-off."""
    assert results["four_synced"] < results["two_synced"] < results["one"], (
        f"not monotone: 1={results['one']:.6f} 2={results['two_synced']:.6f} "
        f"4={results['four_synced']:.6f}"
    )


def test_the_gap_is_worth_the_extra_machines(results):
    """A difference in the fifth decimal would be true and not worth a lab
    machine. Four groups measured about 24% better than one when this was
    written; 15% is a floor that leaves room for seed noise without letting a
    regression to nothing pass."""
    improvement = 1.0 - results["four_synced"] / results["one"]
    assert improvement > 0.15, f"only {improvement:.1%} better than one group"


def test_the_run_is_deterministic(problem):
    """Every seed here is fixed, so a second run must agree exactly. Without
    this the thresholds above are asserted about a different experiment each
    time, and a flaky failure would look like a regression."""
    assert run(problem, groups=2, sync=True) == run(problem, groups=2, sync=True)


def test_the_outer_momentum_default_is_the_one_that_measured_better(problem):
    """Spike 10 found the paper's momentum 0.9 consistently worse here, and the
    shipped default is 0. This pins that choice to a number rather than to a
    comment, so that raising it back to 0.9 has to be a deliberate change with
    its own evidence.
    """
    assert diloco.OUTER_MOMENTUM == 0.0

    with_paper_value = _run_with_momentum(problem, 0.9)
    with_default = _run_with_momentum(problem, diloco.OUTER_MOMENTUM)
    assert with_default < with_paper_value, (
        f"momentum 0.9 now measures better ({with_paper_value:.6f}) than the "
        f"shipped 0.0 ({with_default:.6f}); Spike 10's conclusion has changed"
    )


def _run_with_momentum(problem, momentum: float) -> float:
    was = diloco.OUTER_MOMENTUM
    diloco.OUTER_MOMENTUM = momentum
    try:
        return run(problem, groups=2, sync=True)
    finally:
        diloco.OUTER_MOMENTUM = was
