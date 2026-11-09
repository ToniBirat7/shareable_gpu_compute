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

import statistics
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Any

from daemon.net.endpoints import Endpoint
from daemon.scheduler.failure import NodeHealth, PhiDetector
from daemon.scheduler.topology import TIER_LAB, WIRED_MB_S, Peer
from daemon.utils.locking import guarded, new_lock
from daemon.utils.logging import get_logger

log = get_logger(__name__)

# How many ports above a machine's base its stages may listen on: boundary `j`
# listens on `port + j`, and the firewall range the documents name is 47599
# to 47620.
DATA_PORTS = 21
# Machines turned away at the door, kept for the owner to see. Whoever can
# reach the port can write here, so both the count and the age are bounded.
REFUSED_KEPT = 32
REFUSED_FOR_S = 3600.0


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
    # The worker's release, as it said at registration. Empty from a worker
    # that predates saying.
    version: str = ""
    # Where a peer reaches this worker for the data plane. Reported rather than
    # inferred from the HTTP connection: a worker behind NAT sees a different
    # source address than the one its peers on the LAN must dial.
    host: str = ""
    port: int = 47600
    compute_capability: str = ""
    # Every interface that could carry the data plane, not only the one that
    # routes to the orchestrator. `host` alone is the Wi-Fi address on a laptop
    # with a cable plugged in beside it, and the cable then carries nothing.
    endpoints: tuple[Endpoint, ...] = ()

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("a worker needs a node_id")
        if self.tier not in (1, 2):
            raise ValueError(f"tier must be 1 or 2, got {self.tier}")
        if self.vram_free_gb < 0:
            raise ValueError("vram_free_gb cannot be negative")


@dataclass(frozen=True)
class LinkPath:
    """Where one measured link went: `dst`'s address, and what carried it."""

    addr: str
    kind: str
    mb_s: float
    at: float


def wired_islands(paths: dict[tuple[str, str], LinkPath]) -> list[list[str]]:
    """Machines joined to each other by measured wired links, as sorted groups.

    Connected components over the wired edges, either direction counting: a
    cable carries both ways, and a probe from one end is enough to know it is
    there. A machine with no wired link is not in any island.
    """
    adj: dict[str, set[str]] = {}
    for (src, dst), p in paths.items():
        if p.kind != "wired":
            continue
        adj.setdefault(src, set()).add(dst)
        adj.setdefault(dst, set()).add(src)
    seen: set[str] = set()
    out: list[list[str]] = []
    for start in sorted(adj):
        if start in seen:
            continue
        stack, island = [start], []
        seen.add(start)
        while stack:
            n = stack.pop()
            island.append(n)
            for m in adj[n] - seen:
                seen.add(m)
                stack.append(m)
        out.append(sorted(island))
    return out


# A machine's link to the coordinator, timed from its own sync uploads (O16
# 3.2). Below a megabyte an upload is mostly round trips, and a relay's 130 ms
# would read as a slow link. The median of the last few, because a checkpoint
# sharing the link slows one upload and not the next.
UPLINK_MIN_BYTES = 1_000_000
UPLINK_KEPT = 5
# And no older than this. A laptop's link is the network it is on now, and a
# machine left out of pre-training for a slow one sends no sync that would
# time it again: after a direct path is opened (RELAYED_MACHINE 3.1) it would
# be refused for good. Past this it is unknown, and tried; a group still that
# slow costs the others one barrier's deadline, then is dropped again.
UPLINK_FRESH_S = 6 * 3600.0

# How old a stored link may be and still be restored when the coordinator
# starts. A week: older than that, the machine has likely moved rooms or
# networks, and an unmeasured link is honest where a stale one is not.
LINK_KEPT_S = 7 * 86400.0

# How old a probe may be before its pair is offered for probing again. A cable
# unplugged or a laptop carried to another room changes the answer, and ten
# minutes is long enough that probing never competes with training for the air.
PROBE_STALE_S = 600.0
# A wired path measured slower than a cable carries is asked again at the next
# round rather than in ten minutes: the likeliest reason is another probe into
# the same port at the same moment, and the best number is what `record_link`
# keeps.
PROBE_RECHECK_S = 60.0
# S11. A machine that asked for its probe targets this recently is measuring
# its links: three of its probe rounds, so one late round does not count it out.
PROBING_S = 180.0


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
    # Why the dispatcher holds this machine out of every plan although it
    # answers: it was given a stage and never asked for it (D27). Empty when
    # it is not held out.
    held_out: str = ""

    @property
    def dispatchable(self) -> bool:
        return self.health is NodeHealth.HEALTHY and not self.held_out


class WorkerRegistry:
    """Who is online, how healthy, and what the solver may use."""

    def __init__(self, detector: PhiDetector | None = None):
        self.detector = detector or PhiDetector()
        self._workers: dict[str, WorkerReport] = {}
        # What each machine last said its disk holds (`dscp storage`), for the page.
        self._storage: dict[str, dict[str, Any]] = {}
        self._standby: dict[str, dict[str, Any]] = {}
        # node_id -> what it says is wrong with it now (`daemon/problems.py`).
        self._problems: dict[str, list[dict[str, str]]] = {}
        # node_id -> address -> {port: could the coordinator open it}, from the
        # test a machine asks for when it starts (`set_dialable`).
        self._dialable: dict[str, dict[str, dict[int, bool]]] = {}
        # (name, address) -> a machine that asked to join and was refused. It
        # never registered, so it is on no other list (`note_refused`).
        self._refused: dict[tuple[str, str], dict[str, Any]] = {}
        self._links: dict[tuple[str, str], float] = {}
        # node_id -> its last few uploads to the coordinator, in MB/s. Nothing
        # probes that link, and it is the one every outer step crosses.
        self._uplink: dict[str, deque[tuple[float, float]]] = {}
        # When each machine last asked what to probe (S11).
        self._probing: dict[str, float] = {}
        # (src, dst) -> {port: reachable}. Per port, not per pair (#34).
        self._ports: dict[tuple[str, str], dict[int, bool]] = {}
        # Pairs whose probe found no path (S11), until one is measured.
        self._unreached: set[tuple[str, str]] = set()
        # (src, dst) -> which of dst's addresses the measurement went to, what
        # kind of path that is, and when. What turns "a link" into "the cable"
        # when the dialler's candidates are ordered, and what lets a probe that
        # is old enough be run again.
        self._paths: dict[tuple[str, str], LinkPath] = {}
        # Machines that said goodbye (detach, or an operator's delete), until
        # they register again. A goodbye is not silence: the shields that give
        # a quiet machine the benefit of the doubt during an outer step do not
        # apply to one that announced it was leaving.
        self._left: set[str] = set()
        # node_id -> when it last asked for work (`GET .../assignment`). An idle
        # agent asks every few seconds and a busy one does not, so a machine
        # given a stage that never asks for it is blocked on something its
        # heartbeats do not show: on the pilot, a trainer hung in the driver
        # (BACKLOG D27).
        self._asked: dict[str, float] = {}
        # node_id -> why it is held out of every plan, until it asks again.
        self._held_out: dict[str, str] = {}
        # node_id -> when it last registered, by the wall clock. An agent
        # registers again once a job's trainer has gone, with its card's memory
        # measured then, which a heartbeat does not promise (D115).
        self._registered_at: dict[str, float] = {}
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
        self._registered_at[report.node_id] = time.time()
        self._left.discard(report.node_id)
        for key in [k for k in self._refused if k[0] == report.node_id]:
            del self._refused[key]
        self.detector.heartbeat(report.node_id, at=at)
        log.info(
            "worker re-registered" if again else "worker registered",
            node_id=report.node_id, tier=report.tier,
            vram_free_gb=report.vram_free_gb, tflops=report.tflops,
            gpu=report.gpu_name, pool=len(self._workers),
        )

    @guarded
    def registered_at(self, node_id: str) -> float:
        """When `node_id` last registered, by the wall clock; 0 if never."""
        return self._registered_at.get(node_id, 0.0)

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
    def set_tier(self, node_id: str, tier: int) -> None:
        """Update a worker's tier immediately."""
        w = self._workers.get(node_id)
        if w is not None:
            self._workers[node_id] = replace(w, tier=tier)

    @guarded
    def set_storage(self, node_id: str, storage: dict[str, Any]) -> None:
        """What a worker says its disk holds. Kept as said, minus what is not a number.

        The body is whatever a worker sent, and it ends up on a page: only the
        fields this knows are kept, as the types they should be, and a list
        that is not the folder tree is cut to the length of one.
        """
        if node_id not in self._workers:
            raise KeyError(f"{node_id} has not registered")

        def count(value: Any) -> int | None:
            return int(value) if isinstance(value, int | float) and value >= 0 else None

        folders = storage.get("folders")
        self._storage[node_id] = {
            "free_bytes": count(storage.get("free_bytes")),
            "total_bytes": count(storage.get("total_bytes")) or 0,
            "removable": storage["removable"] if isinstance(
                storage.get("removable"), bool) else None,
            "folders": [
                {
                    "name": str(f.get("name", ""))[:40],
                    "what": str(f.get("what", ""))[:120],
                    "kind": str(f["kind"])[:16] if f.get("kind") else None,
                    "bytes": count(f.get("bytes")) or 0,
                }
                for f in (folders if isinstance(folders, list) else [])[:32]
                if isinstance(f, dict)
            ],
        }

    @guarded
    def storage_of(self, node_id: str) -> dict[str, Any] | None:
        return self._storage.get(node_id)

    @guarded
    def set_problems(self, node_id: str, said: list[dict[str, str]]) -> None:
        """What a worker says is wrong with it now, already cut to the catalogue."""
        if node_id not in self._workers:
            raise KeyError(f"{node_id} has not registered")
        if said != self._problems.get(node_id, []):
            log.info("worker problems", node_id=node_id, codes=[p["code"] for p in said])
        self._problems[node_id] = said

    @guarded
    def set_dialable(
        self, node_id: str, ports: dict[int, bool], address: str = "", first: bool = True,
    ) -> None:
        """Whether the coordinator could open this machine's ports just now.

        Per address the machine asked from, since a firewall can close one
        interface and leave another: `first` starts a round and forgets the
        addresses of the last one, so an interface that went away stops
        counting.

        A peer's own probe says whether *it* can reach one port of another
        (`record_port`). This is the machine asking about itself, before any
        peer has tried: a firewall that drops incoming connections drops
        everybody's, so one closed answer here stands for every peer that has
        not measured otherwise (`ports`), and the machine becomes the end of
        each link that dials.
        """
        if node_id not in self._workers:
            raise KeyError(f"{node_id} has not registered")
        known = {} if first else self._dialable.get(node_id, {})
        if ports != self._dialable.get(node_id, {}).get(address):
            log.info("worker dialled back", node_id=node_id, address=address,
                     open=sorted(p for p, ok in ports.items() if ok),
                     closed=sorted(p for p, ok in ports.items() if not ok))
        self._dialable[node_id] = {**known, address: dict(ports)}

    @guarded
    def _reached(self, node_id: str) -> dict[int, bool]:
        """Each port tested, open if any address of the machine answered on it.

        A peer is handed every address and tries them in turn, so one that
        answers is enough.
        """
        out: dict[int, bool] = {}
        for ports in self._dialable.get(node_id, {}).values():
            for port, ok in ports.items():
                out[port] = out.get(port, False) or ok
        return out

    @guarded
    def note_refused(
        self, name: str, address: str, problem: dict[str, str], at: float | None = None,
    ) -> None:
        """A machine asked to join and was turned away, and why.

        To the person at that machine it says so; to the pool's owner it was
        nothing at all, because a machine that never registers is on no list.
        A machine under a service asks again every half minute, so one entry
        per machine counts its tries instead of growing.
        """
        now = time.time() if at is None else at
        key = (name, address)
        tries = self._refused.pop(key, {}).get("tries", 0) + 1
        self._refused[key] = {
            "name": name, "address": address, "at": now, "tries": tries, **problem,
        }
        while len(self._refused) > REFUSED_KEPT:
            del self._refused[next(iter(self._refused))]

    @guarded
    def refused(self, now: float | None = None) -> list[dict[str, Any]]:
        """Who was turned away in the last hour, newest first."""
        now = time.time() if now is None else now
        for key in [k for k, r in self._refused.items() if now - r["at"] > REFUSED_FOR_S]:
            del self._refused[key]
        return [dict(r) for r in reversed(self._refused.values())]

    @guarded
    def set_standby(self, node_id: str, facts: dict[str, Any]) -> None:
        """What decides how a machine ranks as a coordinator, as it said (D37):
        whether it has a battery, and when it booted. Only those, as their types."""
        if node_id not in self._workers:
            raise KeyError(f"{node_id} has not registered")
        boot = facts.get("boot_at")
        self._standby.setdefault(node_id, {}).update(
            battery=bool(facts.get("battery")),
            boot_at=int(boot) if isinstance(boot, int | float) and boot > 0 else 0,
        )

    @guarded
    def set_replica_held(self, node_id: str, term: int, seq: int) -> None:
        """Which copy of the pool's state a machine said it holds."""
        if node_id in self._workers:
            self._standby.setdefault(node_id, {})["replica"] = (term, seq)

    @guarded
    def standby_of(self, node_id: str) -> dict[str, Any]:
        return dict(self._standby.get(node_id, {}))

    @guarded
    def dialable_of(self, node_id: str) -> bool | None:
        """True, False, or None while the machine has not asked."""
        tested = self._reached(node_id)
        return all(tested.values()) if tested else None

    @guarded
    def problems_of(self, node_id: str) -> list[dict[str, str]]:
        return list(self._problems.get(node_id, []))

    @guarded
    def health_of(self, node_id: str) -> tuple[NodeHealth, str]:
        """A machine's health and why it yielded, if it did. Under the lock:
        the detector's own reads walk a deque a heartbeat appends to (D19)."""
        return self.detector.status(node_id), self.detector.yield_reason(node_id)

    @guarded
    def set_yielded(self, node_id: str, yielded: bool = True, reason: str = "") -> None:
        """One of D18's guards fired, or released. Not a failure."""
        if node_id not in self._workers:
            raise KeyError(f"{node_id} has not registered")
        if self.detector.set_yielded(node_id, yielded, reason):
            log.info(
                "worker yielded" if yielded else "worker released",
                node_id=node_id, reason=reason or None,
            )

    @guarded
    def drop(self, node_id: str, said_goodbye: bool = True) -> None:
        """Remove a machine. By default because it said so (a detach, or an
        operator's delete); `said_goodbye=False` is a machine that simply went
        quiet, which the outer step's shields still protect."""
        gone = self._workers.pop(node_id, None)
        self._storage.pop(node_id, None)
        self._problems.pop(node_id, None)
        self._dialable.pop(node_id, None)
        self._uplink.pop(node_id, None)
        if said_goodbye:
            self._left.add(node_id)
        self.detector.forget(node_id)
        if gone is not None:
            log.info("worker dropped", node_id=node_id, pool=len(self._workers))

    @guarded
    def said_goodbye(self, node_id: str) -> bool:
        """Did this machine leave by saying so, and not come back since?"""
        return node_id in self._left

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
                held_out=self._held_out.get(node_id, ""),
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
    def note_asked(self, node_id: str, at: float | None = None) -> None:
        """This machine asked for work, so whatever held it is over (D27)."""
        self._asked[node_id] = time.monotonic() if at is None else at
        if self._held_out.pop(node_id, None) is not None:
            log.info("machine asks for work again; back in the plans", node_id=node_id)

    @guarded
    def asked_at(self, node_id: str) -> float | None:
        """When this machine last asked for work, on the registry's clock."""
        return self._asked.get(node_id)

    @guarded
    def hold_out(self, node_id: str, why: str) -> None:
        """Leave an answering machine out of every plan until it asks again."""
        if node_id not in self._held_out:
            log.warning("holding a machine out of every plan", node_id=node_id, why=why)
        self._held_out[node_id] = why

    @guarded
    def held_out(self, node_id: str) -> str:
        """Why this machine is held out of every plan; empty when it is not."""
        return self._held_out.get(node_id, "")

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
        self, src: str, dst: str, mb_s: float, port: int | None = None,
        via_addr: str = "", via_kind: str = "", at: float | None = None,
    ) -> None:
        """Measured, directional throughput. Spike 1: the directions differ.

        `port` records *which* port the measurement went over. Reachability used
        to be modelled per pair, and the three-machine pool showed why that is
        not enough: `node-b -> node-a` works on 47600 and nowhere else. Recorded
        as a plain pair, the solver could place that pair at boundary 1, which
        binds 47601, and the stage would hang on connect forever. So it was
        deliberately not recorded at all - which threw away a link that works.

        `via_addr` is which of `dst`'s addresses carried it. A probe reports its
        best path, so after one the orchestrator knows not only that a pair is
        fast but that it is fast *over the cable*, and puts that address first
        when it next tells `src` how to reach `dst`.
        """
        if mb_s <= 0:
            raise ValueError("throughput must be positive; absence is not zero")
        self._unreached.discard((src, dst))
        now = time.monotonic() if at is None else at
        kind = via_kind or "unknown"
        prev = self._paths.get((src, dst))
        # **The best recent number, not the latest.** Idle workers probe at
        # the same moments, and two probes into one machine share its port:
        # on a shaped gigabit switch a 119 MB/s link measured 29-58 MB/s under
        # a colliding probe, below `WIRED_MB_S`, and the island it belonged to
        # came and went with each round. Contention only ever lowers a
        # measurement, so a lower one over the same kind of path does not
        # replace a higher one until that ages out; a link that really got
        # slower shows after `PROBE_STALE_S`.
        if (prev is not None and prev.kind == kind and prev.mb_s > mb_s
                and now - prev.at < PROBE_STALE_S):
            log.info("link measured below its recent best; keeping the best",
                     src=src, dst=dst, mb_s=round(mb_s, 2), best=round(prev.mb_s, 2))
            if port is not None:
                self.record_port(src, dst, port, ok=True)
            return
        self._links[(src, dst)] = mb_s
        self._paths[(src, dst)] = LinkPath(addr=via_addr, kind=kind, mb_s=mb_s, at=now)
        if port is not None:
            self.record_port(src, dst, port, ok=True)
        log.info(
            "link measured", src=src, dst=dst, mb_s=round(mb_s, 2), port=port,
            via=via_addr or None, kind=via_kind or None,
        )

    @guarded
    def record_upload(
        self, node_id: str, size: int, seconds: float, at: float | None = None,
    ) -> None:
        """One upload this machine sent the coordinator, as a timing of its link.

        From the sync itself rather than a probe: the orchestrator already reads
        every byte of it, and it is the transfer whose speed decides whether the
        machine can keep up with the interval.
        """
        if size < UPLINK_MIN_BYTES or seconds <= 0:
            return
        kept = self._uplink.setdefault(node_id, deque(maxlen=UPLINK_KEPT))
        kept.append((time.monotonic() if at is None else at, size / 1e6 / seconds))

    @guarded
    def uplink_of(self, node_id: str, now: float | None = None) -> float | None:
        """MB/s to the coordinator, or None until an upload big enough to time,
        and again once the last was `UPLINK_FRESH_S` ago."""
        t = time.monotonic() if now is None else now
        fresh = [mb_s for at, mb_s in self._uplink.get(node_id, ()) if t - at <= UPLINK_FRESH_S]
        return statistics.median(fresh) if fresh else None

    @guarded
    def restore_link(
        self, src: str, dst: str, mb_s: float, *, via_addr: str, via_kind: str,
        port: int | None, age_s: float,
    ) -> None:
        """A measurement kept from before this coordinator started, `age_s` old.

        Restored as it was, with its age, so it is offered for probing again
        exactly when a measurement that old would have been anyway.
        """
        if mb_s <= 0:
            return
        self._links[(src, dst)] = mb_s
        self._paths[(src, dst)] = LinkPath(
            addr=via_addr, kind=via_kind or "unknown", mb_s=mb_s,
            at=time.monotonic() - max(age_s, 0.0),
        )
        if port is not None:
            self.record_port(src, dst, port, ok=True)

    @guarded
    def path(self, src: str, dst: str) -> LinkPath | None:
        return self._paths.get((src, dst))

    @guarded
    def paths(self) -> dict[tuple[str, str], LinkPath]:
        return dict(self._paths)

    @guarded
    def probe_targets(
        self, node_id: str, busy: set[str] | None = None,
        now: float | None = None, stale_s: float = PROBE_STALE_S,
    ) -> list[WorkerReport]:
        """Peers `node_id` should measure its link to, now.

        Dispatchable ones only, and not ones holding a stage: a probe over Wi-Fi
        is a few megabytes of somebody else's airtime, and a running pipeline is
        the thing that would pay for it. A pair measured within `stale_s` is left
        alone, so a pool settles to one probe per pair per ten minutes.
        """
        t = time.monotonic() if now is None else now
        self._probing[node_id] = t
        busy = busy or set()
        out: list[WorkerReport] = []
        for peer in self.dispatchable_peers(t):
            if peer.node_id == node_id or peer.node_id in busy:
                continue
            seen = self._paths.get((node_id, peer.node_id))
            doubtful = (seen is not None and seen.kind == "wired"
                        and seen.mb_s < WIRED_MB_S and t - seen.at >= PROBE_RECHECK_S)
            if seen is not None and t - seen.at < stale_s and not doubtful:
                continue
            report = self._workers.get(peer.node_id)
            if report is not None:
                out.append(report)
        return out

    @guarded
    def probing(self, node_id: str, now: float | None = None) -> bool:
        """Whether `node_id` is measuring its links: it asked for its probe
        targets within `PROBING_S` (S11). A machine that never asks will never
        send a measurement, and a job is not held waiting for one."""
        t = time.monotonic() if now is None else now
        at = self._probing.get(node_id)
        return at is not None and t - at <= PROBING_S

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
    def record_unreached(self, src: str, dst: str) -> None:
        """`src` probed `dst` and no path answered as `dst` (S11).

        It was printed and dropped, and a pair never measured is assumed
        usable, so two laptops on Wi-Fi with client isolation were planned
        across a boundary that could never connect. Closed on every port a
        boundary could use, as a machine the coordinator cannot dial is, so
        the solver makes `dst` the end that dials or keeps them apart; until a
        probe of the pair gets through. A port measured open stays open.
        """
        self._unreached.add((src, dst))
        log.info("link probe found no path", src=src, dst=dst)

    @guarded
    def links(self) -> dict[tuple[str, str], float]:
        return dict(self._links)

    @guarded
    def ports(self) -> dict[tuple[str, str], dict[int, bool]]:
        out = {pair: dict(seen) for pair, seen in self._ports.items()}
        # A machine the coordinator could not dial is taken to be closed to
        # every peer, on every port a boundary could use, until that peer
        # measures the port itself. Only ever a closed answer: the coordinator
        # getting through says nothing about what a peer's path allows.
        for dst in self._dialable:
            tested = self._reached(dst)
            worker = self._workers.get(dst)
            if worker is None or all(tested.values()):
                continue
            for src in self._workers:
                if src == dst:
                    continue
                seen = out.setdefault((src, dst), {})
                for j in range(DATA_PORTS):
                    seen.setdefault(worker.port + j, False)
        for src, dst in self._unreached:
            worker = self._workers.get(dst)
            if worker is None or src not in self._workers:
                continue
            seen = out.setdefault((src, dst), {})
            for j in range(DATA_PORTS):
                seen.setdefault(worker.port + j, False)
        return out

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


