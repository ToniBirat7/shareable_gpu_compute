"""The live worker set, and how it becomes solver input.

This is the join between two halves that until now did not touch. `dscp-worker`
knows what a machine has; `daemon/scheduler/topology.py` decides where a model
goes. The registry holds what workers report, ages it with the phi-accrual
detector from D13, and hands the solver only the peers that are actually
dispatchable right now.

Filtering matters more than it sounds. `topology.solve()` will happily place a
pipeline stage on a node that stopped answering two minutes ago, because a
`Peer` carries no notion of liveness. Planning against the registry's snapshot
instead of its membership list is what keeps that from happening.

Heartbeats here are HTTP to the orchestrator, not DHT records. `registry.py`
advertises capabilities over hivemind, which suited the peer-to-peer inference
design; D9 has one institution running one orchestrator, and a worker that can
reach it can simply tell it.

On links: there is no default throughput, deliberately. Spike 1 found a 2.7x
directional difference between two laptops of the same model in the same
building, so hardware does not predict link quality and an unmeasured link is
unknown rather than average.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

from daemon.scheduler.failure import NodeHealth, PhiDetector
from daemon.scheduler.topology import TIER_LAB, Peer
from daemon.utils.locking import guarded, new_lock
from daemon.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class WorkerReport:
    """What a worker says about itself.

    Free VRAM rather than total: a lab machine with someone logged in, or a
    laptop running a game, has less to offer than its spec sheet says, and D18's
    guard depends on that being reported honestly.
    """

    node_id: str
    tier: int
    vram_free_gb: float
    vram_total_gb: float = 0.0
    tflops: float = 0.0
    gpu_name: str = ""
    runtime: str = ""
    # Where a peer reaches this worker for the data plane. Reported rather than
    # inferred from the HTTP connection: a worker behind NAT sees a different
    # source address than the one its peers on the LAN must dial.
    host: str = ""
    port: int = 47600
    compute_capability: str = ""

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("a worker needs a node_id")
        if self.tier not in (1, 2):
            raise ValueError(f"tier must be 1 or 2, got {self.tier}")
        if self.vram_free_gb < 0:
            raise ValueError("vram_free_gb cannot be negative")


@dataclass(frozen=True)
class WorkerView:
    """A worker plus what the detector currently thinks of it."""

    report: WorkerReport
    health: NodeHealth
    phi: float
    seconds_since_heartbeat: float
    # Which of D18's guards fired (#35). Empty unless health is YIELDED. The
    # health alone says a machine stepped aside; a fleet page needs to say
    # whether that is a room of unplugged laptops or a rack overheating, and
    # those are the same `yielded`.
    yield_reason: str = ""

    @property
    def dispatchable(self) -> bool:
        return self.health is NodeHealth.HEALTHY


class WorkerRegistry:
    """Who is online, how healthy, and what the solver may use."""

    def __init__(self, detector: PhiDetector | None = None):
        self.detector = detector or PhiDetector()
        self._workers: dict[str, WorkerReport] = {}
        self._links: dict[tuple[str, str], float] = {}
        # (src, dst) -> {port: reachable}. Per port, not per pair (#34).
        self._ports: dict[tuple[str, str], dict[int, bool]] = {}
        # The one lock for this orchestrator's mutable state. `JobQueue` and
        # `Dispatcher` take it from here rather than making their own, so a
        # decision that spans all three is atomic. See `daemon/utils/locking.py`.
        self.lock = new_lock()

    # ───────────────────────── membership ─────────────────────────

    @guarded
    def register(self, report: WorkerReport, at: float | None = None) -> None:
        """Add or replace a worker. Registration counts as a heartbeat."""
        again = report.node_id in self._workers
        self._workers[report.node_id] = report
        self.detector.heartbeat(report.node_id, at=at)
        log.info(
            "worker re-registered" if again else "worker registered",
            node_id=report.node_id, tier=report.tier,
            vram_free_gb=report.vram_free_gb, tflops=report.tflops,
            gpu=report.gpu_name, pool=len(self._workers),
        )

    @guarded
    def heartbeat(
        self,
        node_id: str,
        vram_free_gb: float | None = None,
        at: float | None = None,
    ) -> None:
        """Record liveness, and refresh free VRAM if the worker reported it.

        Unknown nodes are rejected rather than implicitly created: a heartbeat
        carries no capabilities, so accepting one would put a worker in the pool
        with no idea what it can hold.
        """
        if node_id not in self._workers:
            raise KeyError(f"{node_id} has not registered")
        if vram_free_gb is not None:
            old = self._workers[node_id]
            self._workers[node_id] = replace(old, vram_free_gb=vram_free_gb)
        self.detector.heartbeat(node_id, at=at)
        log.debug("worker heartbeat", node_id=node_id, vram_free_gb=vram_free_gb)

    @guarded
    def set_yielded(self, node_id: str, yielded: bool = True, reason: str = "") -> None:
        """One of D18's guards fired, or released. Not a failure."""
        if node_id not in self._workers:
            raise KeyError(f"{node_id} has not registered")
        self.detector.set_yielded(node_id, yielded, reason)
        log.info(
            "worker yielded" if yielded else "worker released",
            node_id=node_id, reason=reason or None,
        )

    @guarded
    def drop(self, node_id: str) -> None:
        gone = self._workers.pop(node_id, None)
        self.detector.forget(node_id)
        if gone is not None:
            log.info("worker dropped", node_id=node_id, pool=len(self._workers))

    # ───────────────────────── observation ─────────────────────────

    @guarded
    def snapshot(self, now: float | None = None) -> list[WorkerView]:
        t = time.monotonic() if now is None else now
        views = [
            WorkerView(
                report=report,
                health=self.detector.status(node_id, now=t),
                phi=self.detector.phi(node_id, now=t),
                seconds_since_heartbeat=self.detector.seconds_since_heartbeat(node_id, t) or 0.0,
                yield_reason=self.detector.yield_reason(node_id),
            )
            for node_id, report in self._workers.items()
        ]
        return sorted(views, key=lambda v: (v.report.tier, v.report.node_id))

    @guarded
    def dispatchable_peers(self, now: float | None = None) -> list[Peer]:
        """Exactly the peers the solver may place work on."""
        return [
            Peer(
                node_id=v.report.node_id,
                tier=v.report.tier,
                vram_free_gb=v.report.vram_free_gb,
                tflops=v.report.tflops,
                # The base the solver adds the boundary index to, so it can work
                # out which port a given arrangement would actually need.
                port=v.report.port,
            )
            for v in self.snapshot(now)
            if v.dispatchable
        ]

    @guarded
    def report(self, node_id: str) -> WorkerReport | None:
        return self._workers.get(node_id)

    @guarded
    def tier1_peers(self, now: float | None = None) -> list[Peer]:
        """The anchor set a job is admitted against (D16)."""
        return [p for p in self.dispatchable_peers(now) if p.tier == TIER_LAB]

    # ───────────────────────── links ─────────────────────────

    @guarded
    def record_link(
        self, src: str, dst: str, mb_s: float, port: int | None = None
    ) -> None:
        """Measured, directional throughput. Spike 1: the directions differ.

        `port` records *which* port the measurement went over. Reachability used
        to be modelled per pair, and the three-machine pool showed why that is
        not enough: `node-b -> node-a` works on 47600 and nowhere else. Recorded
        as a plain pair, the solver could place that pair at boundary 1, which
        binds 47601, and the stage would hang on connect forever. So it was
        deliberately not recorded at all - which threw away a link that works.
        """
        if mb_s <= 0:
            raise ValueError("throughput must be positive; absence is not zero")
        self._links[(src, dst)] = mb_s
        if port is not None:
            self.record_port(src, dst, port, ok=True)
        log.info("link measured", src=src, dst=dst, mb_s=round(mb_s, 2), port=port)

    @guarded
    def record_port(self, src: str, dst: str, port: int, ok: bool) -> None:
        """Whether `src` could open a socket to `dst` on this port.

        Both answers are recorded, and that is the point. "Open on 47600" alone
        cannot constrain anything, because never having tried 47601 is not
        evidence against it; a *blocked* result is what lets the solver rule a
        boundary out. Three states, and the third is the common one:

        - recorded open   -> usable
        - recorded closed -> not usable
        - never tried     -> assumed usable, because absence of a measurement has
          never been treated as evidence anywhere else in this scheduler either
        """
        self._ports.setdefault((src, dst), {})[int(port)] = bool(ok)
        log.info("port probed", src=src, dst=dst, port=port, open=ok)

    @guarded
    def links(self) -> dict[tuple[str, str], float]:
        return dict(self._links)

    @guarded
    def ports(self) -> dict[tuple[str, str], dict[int, bool]]:
        return {pair: dict(seen) for pair, seen in self._ports.items()}

    @guarded
    def unmeasured_pairs(self, now: float | None = None) -> list[tuple[str, str]]:
        """Ordered pairs of dispatchable peers with no measurement either way.

        A plan resting on these is a plan whose communication cost is unknown,
        which `Plan.slowest_boundary_seconds()` now reports as infinite rather
        than as free.
        """
        ids = [p.node_id for p in self.dispatchable_peers(now)]
        return [
            (a, b) for a in ids for b in ids
            if a != b and (a, b) not in self._links
        ]


