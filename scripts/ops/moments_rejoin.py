"""O4, a returning device: which Adam state a stage that sat out should resume with.

A stage trains with AdamW on a small causal transformer over a noisy Markov
chain, sits out from step S, and rejoins at step R onto the weights the run
holds at R. Three arms from the same weights and the same next batches: Adam
state zero, stale (the stage's own from S, what a clear keeps since D31), and
fresh (from R, an oracle no departed stage has). Five seeds each.

torch is in the test image, which mounts `daemon/` and `tests/` only:

    cp scripts/ops/moments_rejoin.py tests/_run.py
    ./scripts/ops/test.sh --torch uv run python tests/_run.py; rm tests/_run.py

Prints one JSON record (`docs/research/o4-rejoin-2026-11-08.json`).
"""

from __future__ import annotations

import copy
import json
import statistics
from collections.abc import Callable

import torch
from torch import nn

VOCAB, CONTEXT, WIDTH = 64, 32, 128
BATCH, AFTER, LR = 32, 40, 3e-3

Batches = Callable[[int, torch.Generator], torch.Tensor]


def markov_chain(seed: int) -> Batches:
    """Sequences where each token has three likely successors, and one in ten is noise."""
    nxt = torch.randint(0, VOCAB, (VOCAB, 3), generator=torch.Generator().manual_seed(seed))

    def batch(n: int, gen: torch.Generator) -> torch.Tensor:
        x = torch.empty(n, CONTEXT + 1, dtype=torch.long)
        x[:, 0] = torch.randint(0, VOCAB, (n,), generator=gen)
        for t in range(CONTEXT):
            pick = nxt[x[:, t], torch.randint(0, 3, (n,), generator=gen)]
            noise = torch.randint(0, VOCAB, (n,), generator=gen)
            x[:, t + 1] = torch.where(torch.rand(n, generator=gen) < 0.1, noise, pick)
        return x

    return batch


class TinyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Parameter(torch.zeros(CONTEXT, WIDTH))
        layer = nn.TransformerEncoderLayer(WIDTH, 4, 4 * WIDTH, 0.0, batch_first=True)
        self.blocks = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(WIDTH, VOCAB)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device)
        h = self.embed(x) + self.position[: x.shape[1]]
        return self.head(self.blocks(h, mask=mask, is_causal=True))


def lm_loss(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    logits = model(x[:, :-1])
    return nn.functional.cross_entropy(logits.reshape(-1, VOCAB), x[:, 1:].reshape(-1))


def run(seed: int, left: int, back: int) -> dict[str, tuple[float, ...]]:
    torch.manual_seed(seed)
    batch = markov_chain(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    held_out = batch(256, torch.Generator().manual_seed(999))
    model = TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    stale = None
    for step in range(back):
        opt.zero_grad()
        lm_loss(model, batch(BATCH, gen)).backward()
        opt.step()
        if step == left - 1:
            stale = copy.deepcopy(opt.state_dict())
    fresh = copy.deepcopy(opt.state_dict())
    weights = copy.deepcopy(model.state_dict())
    where = gen.get_state()
    out: dict[str, tuple[float, ...]] = {}
    for arm, state in (("zero", None), ("stale", stale), ("fresh", fresh)):
        rejoined = TinyLM()
        rejoined.load_state_dict(weights)
        o = torch.optim.AdamW(rejoined.parameters(), lr=LR)
        if state is not None:
            o.load_state_dict(state)
        g = torch.Generator()
        g.set_state(where)
        losses = []
        for _ in range(AFTER):
            o.zero_grad()
            loss = lm_loss(rejoined, batch(BATCH, g))
            loss.backward()
            o.step()
            losses.append(loss.item())
        with torch.no_grad():
            after = lm_loss(rejoined, held_out).item()
        out[arm] = (statistics.mean(losses[:5]), max(losses[:10]),
                    statistics.mean(losses[-10:]), after)
    with torch.no_grad():
        out["before"] = (lm_loss(model, held_out).item(),)
    return out


def arms(left: int, back: int, seeds: int = 5) -> dict[str, object]:
    rows = [run(s, left, back) for s in range(seeds)]
    before = statistics.mean(r["before"][0] for r in rows)
    out: dict[str, object] = {"S": left, "R": back, "seeds": seeds,
                              "held_out_before_rejoin": round(before, 4)}
    names = ("first5_mean", "max_first10", "last10_mean", "held_out_after_40")
    for arm in ("zero", "stale", "fresh"):
        cols = zip(*[r[arm] for r in rows], strict=True)
        out[arm] = {n: round(statistics.mean(c), 4) for n, c in zip(names, cols, strict=True)}
    return out


if __name__ == "__main__":
    # The record was taken on four threads; another count moves the fourth decimal.
    torch.set_num_threads(4)
    print(json.dumps([arms(150, 210), arms(50, 250)], indent=1))
