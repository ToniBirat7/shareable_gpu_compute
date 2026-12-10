"""O3, how stale is too stale: what merging a late group is worth, by how late it is.

The outer step as the pool runs it at `mu = 0` (`daemon/models/diloco.py`): the
new global weights are the mean of the groups that made the step, and a group
that missed step t is folded in at the close of step t+k as
`- w(k) / G * (base_t - its weights)`, with `w(k) = (1 + k) ** -0.8`, `G` the
groups that made that close, a refusal past `MAX_STALENESS` (4), and a refusal
when its pseudo-gradient points against where the others went (cos < 0).

GROUPS copies of `moments_rejoin.TinyLM` on its noisy Markov chain, each with
its own data stream and AdamW whose moments survive every sync (D33). At outer
step T0 group 0 trains its H steps from the global weights, and its result
arrives k steps late: the others close steps T0 to T0+k without it. At the close
of step T0+k four arms leave the same state: `drop` (the refusal, which is what
a re-seed gives), `full` (merged at weight 1), `damped` (at `w(k)`, the pool's
weight) and `pool` (what the pool does: `damped` inside the bound and when the
cosine is not negative, else `drop`). Group 0 then rejoins on the new global
weights with its own moments (D31) and every group trains to ROUNDS.
`on_time` is the same seed with group 0 never late.

Run with any Python that has torch, from the repository:

    "$DATA/dscp/runtime/py312/bin/python" scripts/ops/o3_staleness.py --device cuda

Prints one JSON record (`docs/research/o3-results.json`).
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moments_rejoin import TinyLM, lm_loss, markov_chain  # noqa: E402

GROUPS, H, BATCH = 4, 20, 32
ROUNDS = 30
MAX_STALENESS, EXPONENT = 4, 0.8
ARMS = ("drop", "full", "damped", "pool")
# Set from the command line: the inner learning rate, and the outer step group 0 is late at.
LR, T0 = 3e-4, 3

State = dict[str, torch.Tensor]


def weight(k: int) -> float:
    return float((1.0 + k) ** -EXPONENT)


class Group:
    def __init__(self, seed: int, index: int, device: str) -> None:
        self.model = TinyLM().to(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=LR)
        self.gen = torch.Generator().manual_seed(seed * 100 + index + 1)

    def clone(self) -> Group:
        other = copy.copy(self)
        other.model = copy.deepcopy(self.model)
        other.opt = torch.optim.AdamW(other.model.parameters(), lr=LR)
        other.opt.load_state_dict(copy.deepcopy(self.opt.state_dict()))
        other.gen = torch.Generator()
        other.gen.set_state(self.gen.get_state())
        return other

    def train(self, theta: State, batch, device: str) -> State:
        self.model.load_state_dict(theta)
        for _ in range(H):
            self.opt.zero_grad()
            lm_loss(self.model, batch(BATCH, self.gen).to(device)).backward()
            self.opt.step()
        return {n: t.detach().clone() for n, t in self.model.state_dict().items()}


def mean(states: list[State]) -> State:
    return {n: torch.stack([s[n] for s in states]).mean(0) for n in states[0]}


def cosine(base: State, late: State, current: State) -> float:
    """`base - late` against `base - current`, as `diloco.late_alignment`."""
    dot = mine = theirs = 0.0
    for n in base:
        d = (base[n] - late[n]).double().flatten()
        r = (base[n] - current[n]).double().flatten()
        dot += float(torch.dot(d, r))
        mine += float(torch.dot(d, d))
        theirs += float(torch.dot(r, r))
    return 1.0 if mine == 0 or theirs == 0 else dot / (mine * theirs) ** 0.5


class Run:
    def __init__(self, seed: int, device: str) -> None:
        torch.manual_seed(seed)
        self.device = device
        self.batch = markov_chain(seed)
        self.held_out = self.batch(256, torch.Generator().manual_seed(999)).to(device)
        self.probe = TinyLM().to(device)
        self.groups = [Group(seed, i, device) for i in range(GROUPS)]
        self.theta: State = {
            n: t.detach().clone() for n, t in self.groups[0].model.state_dict().items()
        }

    def score(self, theta: State) -> float:
        self.probe.load_state_dict(theta)
        with torch.no_grad():
            return lm_loss(self.probe, self.held_out).item()

    def step(self, groups: list[Group], theta: State) -> State:
        return mean([g.train(theta, self.batch, self.device) for g in groups])

    def finish(self, groups: list[Group], theta: State, start: int) -> float:
        for _ in range(start, ROUNDS):
            theta = self.step(groups, theta)
        return self.score(theta)


def one_seed(seed: int, stale: list[int], device: str) -> dict[str, object]:
    run = Run(seed, device)
    for _ in range(T0):
        run.theta = run.step(run.groups, run.theta)
    prefix = ([g.clone() for g in run.groups], dict(run.theta))
    out: dict[str, object] = {
        "seed": seed,
        "at_T0": round(run.score(run.theta), 5),
        "on_time": round(run.finish([g.clone() for g in prefix[0]], prefix[1], T0), 5),
    }
    for k in stale:
        groups = [g.clone() for g in prefix[0]]
        base = prefix[1]
        late = groups[0].train(base, run.batch, device)
        theta = base
        for _ in range(k):  # closes T0 .. T0+k-1 without group 0
            theta = run.step(groups[1:], theta)
        current = theta
        closing = run.step(groups[1:], theta)  # the close of T0+k, before the merge
        cos = cosine(base, late, current)
        share = 1.0 / (GROUPS - 1)
        pool_takes = k <= MAX_STALENESS and cos >= 0
        row: dict[str, object] = {"cos": round(cos, 4), "w": round(weight(k), 4)}
        for arm in ARMS:
            w = {"drop": 0.0, "full": 1.0, "damped": weight(k),
                 "pool": weight(k) if pool_takes else 0.0}[arm]
            merged = {n: closing[n] - w * share * (base[n] - late[n]) for n in closing}
            branch = [g.clone() for g in groups]
            row[arm] = {
                "after_merge": round(run.score(merged), 5),
                "end": round(run.finish(branch, merged, T0 + k + 1), 5),
            }
        out[f"k={k}"] = row
    return out


def summarise(rows: list[dict[str, object]], stale: list[int]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k in stale:
        per = [r[f"k={k}"] for r in rows]
        cell: dict[str, object] = {"cos_mean": round(statistics.mean(p["cos"] for p in per), 4),
                                   "w": per[0]["w"]}
        for arm in ARMS[1:]:
            for when in ("after_merge", "end"):
                diffs = [p[arm][when] - p["drop"][when] for p in per]
                cell[f"{arm}_vs_drop_{when}"] = {
                    "mean": round(statistics.mean(diffs), 5),
                    "sd": round(statistics.stdev(diffs), 5) if len(diffs) > 1 else 0.0,
                    "better_in": sum(d < 0 for d in diffs),
                }
        cell["drop_end_vs_on_time"] = round(
            statistics.mean(p["drop"]["end"] - r["on_time"] for p, r in zip(per, rows, strict=True)), 5)
        out[f"k={k}"] = cell
    return out


def main() -> None:
    global LR, T0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--stale", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--late-at", type=int, default=T0)
    a = ap.parse_args()
    LR, T0 = a.lr, a.late_at
    torch.set_num_threads(4)
    rows = [one_seed(s, a.stale, a.device) for s in range(a.seeds)]
    print(json.dumps({
        "groups": GROUPS, "inner_steps": H, "rounds": ROUNDS, "late_at": T0,
        "lr": LR, "device": a.device, "seeds": a.seeds,
        "summary": summarise(rows, a.stale), "runs": rows,
    }, indent=1))


if __name__ == "__main__":
    main()
