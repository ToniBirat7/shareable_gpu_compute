"""What each worker runs, derived from a plan (split out of `jobs.py`, W25).

A plan says which layers sit where; an `Assignment` adds what a worker needs to
launch: its layers, and for each neighbour whether it answers or dials, at
which addresses, in which order (D28, D43).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from daemon.net.endpoints import DialCandidate, dial_candidates, dial_spec
from daemon.node.workers import LinkPath, WorkerRegistry, WorkerReport
from daemon.scheduler.topology import TIER_LAB, Stage, carries
from daemon.utils.logging import get_logger

if TYPE_CHECKING:
    from daemon.scheduler.jobs import Job

log = get_logger(__name__)

# T14b. Steps between checkpoints before anything is measured, and the most a
# launch's interval grows to, as doublings of it (Daly, `checkpoint_interval`).
DEFAULT_CHECKPOINT_EVERY = 20


@dataclass(frozen=True)
class Link:
    """One end of a connection to an adjacent stage.

    Exactly one of `listen_port` and `dial` is set.
    """

    listen_port: int | None = None
    dial: str | None = None      # "host:port"
    # Every address the listening end advertised, in the order the dialler
    # should try them: the cable first. `dial` stays for a worker too old to
    # read this, and is the first of these a worker without zones can use.
    candidates: tuple[DialCandidate, ...] = ()


@dataclass(frozen=True)
class Assignment:
    """What one worker should actually run, derived from a plan.

    A plan says which layers sit where. A worker needs more before it can
    launch: which layers, and for each neighbour whether it answers or dials.
    """

    job_id: str
    model_name: str
    dtype: str
    node_id: str
    group_id: int
    stage_index: int
    total_stages: int
    layer_start: int
    layer_end: int
    holds_embedding: bool
    holds_head: bool
    upstream: Link | None        # toward stage_index - 1
    downstream: Link | None      # toward stage_index + 1
    bytes_required: int
    steps: int = 24
    microbatches: int = 1
    batch: int = 2
    seq_len: int = 2048
    gradient_checkpointing: bool = False
    # The trainer shards by group, so a stage has to know which one it is in.
    # Its own `group_id` is already on the assignment; `groups` is how many
    # there are, which only the plan knows.
    groups: int = 1
    dataset: str = ""
    generate: str = ""
    eval_every: int = 0
    eval_batches: int = 4
    recompute: str = "none"
    loss_chunk: int = 0
    boundary_codec: str = "none"
    inner_moments: str = "keep"
    sync_codec: str = "none"
    # D21. From the job, never per machine: two stages in different modes write
    # incompatible shards, and the one that adapted a frozen base has no weights
    # to contribute to the merge at all.
    mode: str = "lora"
    init: str = "pretrained"
    optimizer: str = "adamw"
    # DiLoCo outer sync interval (#31). From the job, like `eval_every` and for
    # a sharper reason: a stage syncing on different steps from its peers has
    # its group averaged in at a point in the schedule nobody chose.
    sync_every: int = 0
    # Sprint E. On the job and not the machine, for the reason `sync_every` is:
    # two groups on different learning rates are averaged together as though
    # they were not.
    lr_schedule: str = "wsd"
    decay_steps: int = 0
    warmup_steps: int = 0
    lr: float = 1e-3
    weight_decay: float = 0.0
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    # Set when this job is picking up after a machine went away. The worker
    # fetches the merged adapter and hands the trainer the layers it needs; -1
    # means start from scratch.
    resume_step: int = -1
    skip_steps: int = 0
    # D25. The half-open range of positions in the global order this group is
    # leased for the coming interval, and which epoch's permutation they are
    # positions in. `-1` means no lease, which is what a job whose corpus size
    # nobody has reported yet gets: the trainer then derives its span from
    # `groups` exactly as it always did. That fallback is why turning this on
    # cannot break a running job.
    span_start: int = -1
    span_end: int = -1
    span_epoch: int = 0
    # D35. Optimizer updates per step for this stage's group.
    rate: float = 1.0
    # T14b. The launch's checkpoint interval, the same for every stage.
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY


def _port_of(reports: list[WorkerReport | None], j: int, idx: int) -> int:
    """The port boundary `j` binds if stage `idx` answers it."""
    report = reports[idx]
    return (report.port if report is not None else 47600) + j


def _dialable(
    stages: list[Stage],
    reports: list[WorkerReport | None],
    ports: dict[tuple[str, str], dict[int, bool]] | None,
    j: int,
    listen_at: int,
) -> bool:
    """Can the other end of boundary `j` reach `listen_at` on the port it binds?

    Module level rather than a closure inside the loop. Both helpers read `j`,
    and a function defined in a loop that captures the loop variable is a bug
    waiting for someone to defer the call - which ruff's B023 says out loud.
    """
    dial_from = j + 1 if listen_at == j else j
    return carries(
        ports,
        stages[dial_from].node_id,
        stages[listen_at].node_id,
        _port_of(reports, j, listen_at),
    )


def _link_owners(
    stages: list[Stage],
    reports: list[WorkerReport | None],
    links: dict[tuple[str, str], float] | None = None,
    ports: dict[tuple[str, str], dict[int, bool]] | None = None,
) -> list[tuple[int, int]]:
    """For each adjacent pair, which stage answers and on which port.

    **The Tier 1 machine answers and the other dials.** Conflating "which layers
    do I hold" with "which end of the socket am I" cost a real run: a laptop was
    bound to a port its own firewall dropped while the lab machine's inbound was
    open the whole time. A lab machine has a stable address and rules an
    administrator can change; a volunteer laptop does not. D16, seen from the
    transport side.

    Link `j` listens on `base + j`, so a node holding two links does not try to
    bind one port twice. A group of P stages needs P-1 consecutive ports
    reachable on whichever machines answer.
    """
    reach = links or {}
    owners: list[tuple[int, int]] = []
    for j in range(len(stages) - 1):
        upper, lower = reports[j], reports[j + 1]
        upper_is_lab = upper is not None and upper.tier == TIER_LAB
        lower_is_lab = lower is not None and lower.tier == TIER_LAB
        # With two lab machines or none, the upper stage answers, so the result
        # is deterministic rather than dependent on iteration order.
        listener = j if upper_is_lab or not lower_is_lab else j + 1
        # Tier is a proxy for "has an address the other end can open a socket
        # to". A measurement is that fact itself, so it wins when the two
        # disagree: if nobody has ever reached the machine the tiers chose and
        # somebody has reached the other one, the other one answers. Only ever
        # swaps on positive evidence for the alternative and none for the
        # preference, so an unmeasured pool behaves exactly as it did.
        other = j + 1 if listener == j else j
        chosen_id, other_id = stages[listener].node_id, stages[other].node_id
        if (other_id, chosen_id) not in reach and (chosen_id, other_id) in reach:
            listener = other

        # And per port (#34). The planner ordered these stages using
        # `boundary_is_workable`, which asks whether *either* end could answer;
        # the choice of which one is made here. Picking the end the other cannot
        # dial on this boundary's port would take an arrangement the planner
        # accepted for a good reason and make it hang on connect - so the same
        # rule has to run in both places.
        #
        # Only ever swaps away from a port measured closed and toward one that
        # is not, so a pool nobody has probed lands exactly where it did before.
        if not _dialable(stages, reports, ports, j, listener):
            alternative = j + 1 if listener == j else j
            if _dialable(stages, reports, ports, j, alternative):
                log.info(
                    "boundary listener swapped: the chosen end's port is blocked",
                    boundary=j, was=stages[listener].node_id,
                    now=stages[alternative].node_id,
                    port=_port_of(reports, j, listener),
                )
                listener = alternative

        owner = reports[listener]
        base = owner.port if owner is not None else 47600
        owners.append((listener, base + j))
    return owners


def _end_of_link(
    j: int, me: int, owners: list[tuple[int, int]], reports: list[WorkerReport | None],
    stages: list[Stage] | None = None,
    measured: dict[tuple[str, str], LinkPath] | None = None,
) -> Link | None:
    """This stage's end of link `j`, or None when it has no such link.

    The dialling end gets every address the listener advertised, ordered by
    `dial_candidates`: the address a probe from this dialler reached first, then
    the cable, then the address that routes to the orchestrator.
    """
    if not 0 <= j < len(owners):
        return None
    listener, port = owners[j]
    if listener == me:
        return Link(listen_port=port)
    other = reports[listener]
    host = other.host if other is not None and other.host else ""
    if other is None:
        return Link(dial=f"{host}:{port}")
    seen = ""
    if stages is not None and measured:
        p = measured.get((stages[me].node_id, stages[listener].node_id))
        seen = p.addr if p is not None else ""
    cands = tuple(dial_candidates(other.endpoints, host, port, measured_addr=seen))
    return Link(dial=dial_spec(list(cands)) or f"{host}:{port}", candidates=cands)


def assignments_for_plan(job: Job, registry: WorkerRegistry) -> list[Assignment]:
    """Turn a planned job into one launch spec per participating worker.

    Takes the orchestrator lock explicitly: this is a module function, so the
    decorator the classes use does not reach it, and it reads `job.plan` across
    several registry calls while the dispatcher may be replacing that plan.
    """
    with registry.lock:
        return _assignments_for_plan(job, registry)


def _assignments_for_plan(job: Job, registry: WorkerRegistry) -> list[Assignment]:
    if job.plan is None:
        return []

    out: list[Assignment] = []
    for group in job.plan.groups:
        stages = list(group.stages)
        reports = [registry.report(s.node_id) for s in stages]
        owners = _link_owners(stages, reports, registry.links(), registry.ports())
        measured = registry.paths()
        for i, stage in enumerate(stages):
            out.append(
                Assignment(
                    job_id=job.job_id,
                    model_name=job.model_name,
                    dtype=job.dtype,
                    node_id=stage.node_id,
                    group_id=group.group_id,
                    stage_index=i,
                    total_stages=len(stages),
                    layer_start=stage.layer_start,
                    layer_end=stage.layer_end,
                    holds_embedding=stage.holds_embedding,
                    holds_head=stage.holds_head,
                    upstream=_end_of_link(i - 1, i, owners, reports, stages, measured),
                    downstream=_end_of_link(i, i, owners, reports, stages, measured),
                    bytes_required=stage.bytes_required,
                    steps=job.steps,
                    groups=job.plan.num_groups if job.plan else 1,
                    dataset=job.dataset,
                    generate=job.generate,
                    eval_every=job.eval_every,
                    sync_every=job.sync_every,
                    lr_schedule=job.lr_schedule,
                    decay_steps=job.decay_steps,
                    warmup_steps=job.warmup_steps,
                    lr=job.lr,
                    weight_decay=job.weight_decay,
                    lora_rank=job.lora_rank,
                    lora_alpha=job.lora_alpha,
                    lora_dropout=job.lora_dropout,
                    eval_batches=job.eval_batches,
                    recompute=job.recompute,
                    loss_chunk=job.loss_chunk,
                    boundary_codec=job.boundary_codec,
                    inner_moments=job.inner_moments,
                    sync_codec=job.sync_codec,
                    mode=job.mode,
                    init=job.init,
                    optimizer=job.optimizer,
                    microbatches=job.microbatches,
                    batch=job.batch,
                    seq_len=job.seq_len,
                    gradient_checkpointing=job.gradient_checkpointing,
                    # Per group (#32): a group replaced on its own resumes at
                    # the last outer sync, not at the job's own resume point,
                    # because the global weights it loads are the state there.
                    resume_step=job.group_resume.get(
                        group.group_id, job.resume_step
                    ),
                    # Steps' worth of windows to step past after resuming. PaLM
                    # found that the same batches from a *different* earlier
                    # checkpoint did not spike, so the rewind is what fixes it
                    # and this is insurance against the same combination
                    # recurring immediately.
                    skip_steps=job.group_skip.get(group.group_id, 0),
                    rate=job.group_rates.get(group.group_id, 1.0),
                    checkpoint_every=job.checkpoint_every,
                )
            )
    return out
