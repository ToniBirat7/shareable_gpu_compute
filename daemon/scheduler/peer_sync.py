"""A peer outer sync: the groups of a wired island average among themselves.

`docs/design/PEER_SYNC.md` is the design; this is the orchestrator's arithmetic
for it, with no state and no lock, so every rule here is testable by itself.
The state (who sent a manifest, which step fell back) lives on the job and is
changed only under the queue's lock, in `jobs.py`.

The orchestrator stays the barrier and the record. What moves off it is the
bytes: each stage's replicas, one per group, exchange their weights over the
switch, each averages the tensors it owns, and each owner sends the orchestrator
only its own averaged share. Anything this module cannot vouch for is the hub.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daemon.models import diloco
from daemon.net.codec import SCALE
from daemon.net.endpoints import dial_candidates
from daemon.node.workers import LinkPath, WorkerReport
from daemon.scheduler.topology import WIRED_MB_S

# Where a worker listens for its peers' parts during an exchange: the top of
# the 47599-47620 range every firewall instruction already opens
# (`docs/reference/DEPLOYMENT.md`), and far from the 47600 + j a pipeline's
# boundaries take, so a sync and a boundary never meet on one socket.
SYNC_PORT = 47620
# The same place for a worker that registered another data port, which is how a
# card after the first on one machine is told apart (O15): its whole block moves
# by the same amount, so the sync stays this far above its data plane.
SYNC_OFFSET = SYNC_PORT - 47600


def sync_port(report: WorkerReport | None) -> int:
    """Where this worker listens for a peer sync."""
    return report.port + SYNC_OFFSET if report is not None else SYNC_PORT

# From the plan to the last owner's share. Past it the step goes to the hub,
# where the ordinary barrier and its deadline take over. A share at 1.7B on a
# gigabit switch is seconds of bytes and seconds of arithmetic.
PEER_TIMEOUT_S = 300.0


@dataclass
class PeerStep:
    """One outer step's peer exchange, as far as it has got. In memory only: a
    restarted orchestrator has none, and every member's next poll is told to
    use the hub, which is the path that survives restarts."""

    manifests: dict[str, dict[str, int]] = field(default_factory=dict)
    began: float = 0.0
    views: dict[str, dict[str, Any]] = field(default_factory=dict)
    planned_at: float = 0.0
    shares: dict[str, Path] = field(default_factory=dict)
    # Why this step went to the hub; empty while it has not.
    hub: str = ""
    closed: bool = False


def by_stage(stages: dict[str, tuple[int, int]]) -> list[list[str]]:
    """Each stage's replicas, one per group in group order.

    `stages` maps a node to `(group, stage index)`. Raises `ValueError` when the
    groups do not all have the same stages, which a peer exchange cannot pair.
    """
    groups: dict[int, dict[int, str]] = {}
    for node, (g, s) in stages.items():
        groups.setdefault(g, {})[s] = node
    shapes = {tuple(sorted(stage_map)) for stage_map in groups.values()}
    if len(shapes) != 1:
        raise ValueError("the groups do not hold the same stages")
    (indices,) = shapes
    return [[groups[g][s] for g in sorted(groups)] for s in indices]


def one_island(members: list[str], links: dict[tuple[str, str], float]) -> bool:
    """Is every pair measured at cable speed, in either direction?

    Every pair, not a chain: an exchange is all-to-all, and one pair over the
    air would carry its share of the bytes at the air's speed.
    """
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            if max(links.get((a, b), 0.0), links.get((b, a), 0.0)) < WIRED_MB_S:
                return False
    return True


def plan(
    stages: list[list[str]],
    manifests: dict[str, dict[str, int]],
    reports: dict[str, WorkerReport | None],
    measured: dict[tuple[str, str], LinkPath],
    token: str,
) -> dict[str, dict[str, Any]]:
    """Every member's view of the exchange: who its peers are, how to reach
    each from where it stands, and which tensors every member owns.

    Raises `ValueError` when a stage's manifests differ, since members that do
    not hold the same tensors have nothing to average name by name, and when a
    manifest lists an int8 scale as a tensor of its own: a scale belongs to its
    tensor's owner, and the worker folds its bytes in.

    `token` is this step's, shown to every member and required on every
    connection of the exchange, so nobody else on the switch can add a part.
    """
    views: dict[str, dict[str, Any]] = {}
    for s, members in enumerate(stages):
        first = manifests[members[0]]
        if any(name.endswith(SCALE) for name in first):
            raise ValueError("a manifest lists an int8 scale as a tensor of its own")
        if any(manifests[m] != first for m in members[1:]):
            raise ValueError(f"stage {s}'s replicas do not hold the same tensors")
        owners = diloco.owners(first, len(members))
        for i, me in enumerate(members):
            peers = []
            for j, other in enumerate(members):
                r = reports.get(other)
                host = r.host if r is not None and r.host else ""
                seen = measured.get((me, other))
                cands = dial_candidates(
                    r.endpoints if r is not None else (), host, sync_port(r),
                    measured_addr=seen.addr if seen is not None else "",
                ) if j != i else []
                peers.append({"node": other, "candidates": [c.as_dict() for c in cands]})
            views[me] = {"path": "peer", "stage": s, "me": i, "port": sync_port(reports.get(me)),
                         "token": token, "members": peers, "owners": owners}
    return views
