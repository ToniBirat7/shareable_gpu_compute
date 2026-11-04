"""TOPLOC-style commitments, so D14's "verified" can mean the arithmetic (#33).

D14 says credit meters **verified** work. What `corroborated_steps` actually
checks is whether a stage's *step count* matched its group's median - a real
check on a real lie, and not a check on any arithmetic. Its own docstring said
so: *"that comparison needs the same microbatch computed twice, and nothing
recomputes anything yet."* Meanwhile `tolerance.py` has been built and
calibrated across two GPU architectures since Spike 8 and had no caller at all.

This is the piece between them.

## Why not recompute everything

Because it doubles the cost of the pool. TOPLOC's insight is that you do not
have to: commit to a small, hard-to-fake summary of a hidden state, then
recompute only **sampled** batches - about 1% throughput - and because a worker
cannot know which batches will be checked, honesty is incentivised on all of
them. The activation crossing a stage boundary is already exactly the object to
commit to, and it is already in memory.

## Why the commitment is top-k by magnitude, and not a hash

D14 rejects hashing outright, measured rather than assumed: Spike 2b ran the
same computation on two consumer x86 chips and got gradients differing by 1.49e-08
while one machine alone was bit-exact. Reduction order differs, float addition is
not associative, and **an honest peer on different hardware produces different
bits.** A hash flags every heterogeneous node as a cheat, and a heterogeneous
pool is the whole project.

So the commitment is values, compared within `tolerance.py`'s calibrated bounds.
Top-k *by magnitude* rather than k positions of the prover's choosing, because
the choice is the attack: a prover who picks the positions could compute only
those.

## The three checks, and what each one catches

A verifier recomputes the whole tensor and asks:

1. **The committed values are right.** Look up the prover's own indices in the
   recomputed tensor. Using the prover's indices rather than the verifier's is
   what makes near-ties harmless - two honest peers may order two nearly-equal
   values differently, and demanding the same index *set* would fail them for
   being honest on different hardware.

2. **They really are the top-k.** Compare the committed magnitudes, sorted,
   against the recomputation's own top-k magnitudes. This is what stops check 1
   being circular: a prover who committed to k arbitrary positions it had
   computed carefully passes 1 and fails this, because its magnitudes are not
   the largest ones.

3. **The rest of the tensor exists.** The L2 norm is a whole-tensor property, so
   a tensor that agrees at k positions and is noise everywhere else fails here.
   Cheap - one pass the verifier is making anyway.

None of the three is sufficient alone and the combination is not a proof. It
raises the cost of faking a microbatch above the cost of computing it, which is
what an incentive scheme needs; it is not zkML, which D14 already records as
non-viable at these overheads.

## What this module is not

It does not decide *which* microbatches to check, or ask anyone to recompute
one. It is the arithmetic. Sampling and the challenge round trip are the
orchestrator's, and are what turn this from a primitive into verification.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from daemon.accounting.tolerance import Divergence, compare, tolerance_for

# How many elements a commitment carries.
#
# Small enough to be free on the wire - 32 floats and 32 indices against a 2.62
# MB activation - and large enough that matching all of them by luck is not a
# strategy. The number is not load-bearing: a pool that wants more can raise it,
# and a commitment says its own `k` so an old one stays readable.
DEFAULT_K = 32

# A commitment nobody could check is worse than none, because it looks like
# verification. Refused rather than truncated.
MAX_K = 4096
# The most windows one claim may name: a micro-batch's rows, far above any batch.
MAX_WINDOWS = 1024


class CommitError(ValueError):
    """A commitment that cannot be trusted to describe what it claims to."""


@dataclass(frozen=True)
class Commitment:
    """What a stage claims about one microbatch's boundary activation."""

    job_id: str
    node_id: str
    step: int
    microbatch: int
    layer_start: int
    layer_end: int
    dtype: str
    # The whole tensor's element count and L2 norm. Both are whole-tensor
    # properties, so neither can be produced from a partial computation.
    count: int
    norm: float
    indices: tuple[int, ...]
    values: tuple[float, ...]
    # The windows the micro-batch was made of, by id in `corpus`, cut `width`
    # wide (D20). A leased stage trains what it was handed (D25), which a
    # verifier rebuilding the stream from the step reads differently, so a
    # claim says what it read. Empty from a stage that does not know.
    windows: tuple[int, ...] = ()
    corpus: str = ""
    width: int = 0

    @property
    def k(self) -> int:
        return len(self.indices)

    def as_json(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id, "node_id": self.node_id,
            "step": self.step, "microbatch": self.microbatch,
            "layers": [self.layer_start, self.layer_end],
            "dtype": self.dtype, "count": self.count, "norm": self.norm,
            "indices": list(self.indices), "values": list(self.values),
            **({"windows": list(self.windows), "corpus": self.corpus, "width": self.width}
               if self.windows else {}),
        }

    @classmethod
    def from_json(cls, got: dict[str, Any], node_id: str = "") -> Commitment:
        """Parse one, taking the node from the caller rather than the payload.

        The trainer does not know its own node id and must not claim one: the
        orchestrator passes the id the upload was *authenticated* as, so a stage
        cannot commit as another stage. `node_id` in the body is ignored when
        one is given.
        """
        try:
            start, end = got["layers"]
            made = cls(
                job_id=str(got["job_id"]),
                node_id=node_id or str(got.get("node_id", "")),
                step=int(got["step"]), microbatch=int(got["microbatch"]),
                layer_start=int(start), layer_end=int(end),
                dtype=str(got["dtype"]), count=int(got["count"]),
                norm=float(got["norm"]),
                indices=tuple(int(i) for i in got["indices"]),
                values=tuple(float(v) for v in got["values"]),
                windows=tuple(int(w) for w in got.get("windows") or ()),
                corpus=str(got.get("corpus") or ""),
                width=int(got.get("width") or 0),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CommitError(f"not a usable commitment: {exc}") from exc
        made.validate()
        return made

    def validate(self) -> None:
        """Everything checkable about a commitment without recomputing anything.

        Run on arrival, because these arrive over HTTP from other people's
        machines and a malformed one should be refused at the door rather than
        by whatever reads it next.
        """
        if len(self.indices) != len(self.values):
            raise CommitError(
                f"{len(self.indices)} indices against {len(self.values)} values"
            )
        if not self.indices:
            raise CommitError("a commitment to nothing verifies nothing")
        if self.windows:
            if len(self.windows) > MAX_WINDOWS or any(w < 0 for w in self.windows):
                raise CommitError(f"a claim names at most {MAX_WINDOWS} windows, each an id")
            # A name the coordinator opens a file by: its own corpora's shape only.
            if not self.corpus or len(self.corpus) > 128 or not all(
                    c.isalnum() or c in "-_." for c in self.corpus) or self.corpus.startswith("."):
                raise CommitError("a claim's windows need the corpus they are from")
            if self.width < 2:
                raise CommitError("a claim's windows need the width they were cut at")
        if len(self.indices) > MAX_K:
            raise CommitError(f"k={len(self.indices)} is above the {MAX_K} limit")
        if len(set(self.indices)) != len(self.indices):
            # The same position twice is a commitment to fewer elements than it
            # claims, and it would pass every check below.
            raise CommitError("an index appears twice")
        if self.count <= 0:
            raise CommitError("a tensor of no elements")
        if len(self.indices) > self.count:
            raise CommitError(
                f"k={len(self.indices)} elements committed from a {self.count}-element tensor"
            )
        if any(not 0 <= i < self.count for i in self.indices):
            raise CommitError("an index falls outside the tensor")
        if not all(math.isfinite(v) for v in self.values) or not math.isfinite(self.norm):
            raise CommitError("a non-finite value; that is a broken answer, not a distant one")
        try:
            # A precision nobody calibrated has no tolerance, and inventing one
            # would be verifying against a number somebody made up. Re-raised as
            # a `CommitError` so every rejection from here is one kind of thing.
            tolerance_for(self.dtype)
        except ValueError as exc:
            raise CommitError(str(exc)) from exc


@dataclass(frozen=True)
class Evidence:
    """What a verifier reports back, and deliberately not the whole tensor.

    A real boundary activation is around a million floats. Posting it is ~20 MB
    of JSON per spot-check, which turns a 1% sampling scheme into a bandwidth
    problem on the network this project exists to work around. Everything the
    three checks need is four small things, so those are what cross the wire.

    The verifier does no judging. It reports what it computed - the values at
    positions it was told to look at, its own top-k magnitudes, the norm and the
    element count - and the orchestrator compares them against the claim. A
    verifier can therefore decline to answer, and cannot decide an answer.
    """

    count: int
    norm: float
    #: The recomputed values at *the claim's* indices, in the claim's order.
    at_indices: tuple[float, ...]
    #: The verifier's own top-k magnitudes, sorted descending. Its own, because
    #: check 2 asks whether the claim's values really are the largest, and only
    #: the verifier's tensor can answer that.
    top_magnitudes: tuple[float, ...]

    def as_json(self) -> dict[str, Any]:
        return {
            "count": self.count, "norm": self.norm,
            "at_indices": list(self.at_indices),
            "top_magnitudes": list(self.top_magnitudes),
        }

    @classmethod
    def from_json(cls, got: dict[str, Any]) -> Evidence:
        try:
            return cls(
                count=int(got["count"]), norm=float(got["norm"]),
                at_indices=tuple(float(v) for v in got["at_indices"]),
                top_magnitudes=tuple(float(v) for v in got["top_magnitudes"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CommitError(f"not usable evidence: {exc}") from exc


def evidence_from(claim: Commitment, recomputed: Sequence[float]) -> Evidence:
    """Reduce a whole recomputed tensor to what a verdict needs."""
    if len(recomputed) != claim.count:
        raise CommitError(
            f"recomputed {len(recomputed)} elements against a claim about "
            f"{claim.count}; this is a different tensor, not a distant one"
        )
    return Evidence(
        count=len(recomputed),
        norm=l2(recomputed),
        at_indices=tuple(float(recomputed[i]) for i in claim.indices),
        top_magnitudes=tuple(
            sorted((abs(float(v)) for v in recomputed), reverse=True)[:claim.k]
        ),
    )


@dataclass(frozen=True)
class Verdict:
    """Why a commitment was accepted or rejected."""

    ok: bool
    reason: str
    values: Divergence | None = None
    magnitudes: Divergence | None = None
    norm_error: float = 0.0

    def as_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "reason": self.reason,
            "values": self.values.as_json() if self.values else None,
            "magnitudes": self.magnitudes.as_json() if self.magnitudes else None,
            "norm_error": self.norm_error,
        }


def l2(values: Sequence[float]) -> float:
    """The tensor's norm, accumulated in float. `math.fsum` because a naive sum
    over a million squares loses low bits, and the number is being compared
    against another machine's version of it."""
    return math.sqrt(math.fsum(float(v) * float(v) for v in values))


def commit(
    flat: Sequence[float], *, job_id: str, node_id: str, step: int,
    microbatch: int, layer_start: int, layer_end: int, dtype: str = "float32",
    k: int = DEFAULT_K,
) -> Commitment:
    """Summarise one boundary activation into something a verifier can check.

    `flat` is the activation as a flat sequence. Taken as plain floats rather
    than a tensor so that this module needs no torch and can be tested in the
    image that has never installed it - the same split `adapter.py` and
    `wire.py` already make.
    """
    if not flat:
        raise CommitError("nothing to commit to")
    if k <= 0:
        raise CommitError(f"k={k} commits to nothing")
    k = min(k, len(flat), MAX_K)

    # By magnitude, and the tie-break is the index so that two runs on one
    # machine produce the same commitment. Sorting the whole tensor is O(n log n)
    # where a heap would be O(n log k); at 32 of a few hundred thousand it has
    # never been the expensive part of a training step, and the simpler code is
    # worth more than the constant.
    order = sorted(range(len(flat)), key=lambda i: (-abs(flat[i]), i))[:k]
    indices = tuple(sorted(order))
    made = Commitment(
        job_id=job_id, node_id=node_id, step=step, microbatch=microbatch,
        layer_start=layer_start, layer_end=layer_end, dtype=dtype,
        count=len(flat), norm=l2(flat),
        indices=indices, values=tuple(float(flat[i]) for i in indices),
    )
    made.validate()
    return made


def check(claim: Commitment, recomputed: Sequence[float]) -> Verdict:
    """Does a recomputation of the same microbatch bear out what was claimed?

    Takes the whole tensor, which is what a caller holding one has. It reduces
    to `Evidence` and defers, so there is exactly one implementation of the
    comparison and the wire path is not the lightly-tested one.
    """
    claim.validate()
    try:
        return check_against(claim, evidence_from(claim, recomputed))
    except CommitError as exc:
        return Verdict(ok=False, reason=str(exc))


def check_against(claim: Commitment, got: Evidence) -> Verdict:
    """The three checks, against what a verifier reported.

    See the module docstring for what each one catches. They are evaluated in
    order and the first failure is the reason, because the first failure is the
    most specific thing that is wrong.
    """
    claim.validate()
    if got.count != claim.count:
        return Verdict(
            ok=False,
            reason=(
                f"the verifier computed {got.count} elements against a claim "
                f"about {claim.count}; this is a different tensor, not a "
                f"distant one"
            ),
        )
    if len(got.at_indices) != claim.k or len(got.top_magnitudes) != claim.k:
        return Verdict(
            ok=False,
            reason=(
                f"evidence covers {len(got.at_indices)} of the claim's "
                f"{claim.k} positions"
            ),
        )
    if not math.isfinite(got.norm) or any(
        not math.isfinite(v) for v in (*got.at_indices, *got.top_magnitudes)
    ):
        return Verdict(ok=False, reason="the recomputation is not finite")

    # 1. The committed values, at the prover's own indices.
    values = compare(list(claim.values), list(got.at_indices), claim.dtype)
    # 2. Are those really the largest? Sorted magnitudes, so a different
    #    ordering of equal values is not a disagreement.
    theirs = sorted((abs(v) for v in claim.values), reverse=True)
    magnitudes = compare(theirs, list(got.top_magnitudes), claim.dtype)
    # 3. The rest of the tensor.
    _, rtol = tolerance_for(claim.dtype)
    norm_error = (
        abs(got.norm - claim.norm) / got.norm if got.norm else abs(claim.norm)
    )

    if not values.agrees:
        reason = (
            f"{values.violations} of {values.count} committed values are outside "
            f"the calibrated tolerance for {claim.dtype}"
        )
    elif not magnitudes.agrees:
        reason = (
            f"the committed values are not this tensor's largest {claim.k}: "
            f"{magnitudes.violations} of {claim.k} magnitudes disagree. A "
            f"commitment to positions of the prover's choosing is one it could "
            f"have computed alone."
        )
    elif norm_error > rtol:
        reason = (
            f"the tensor's norm is off by {norm_error:.3e} against an rtol of "
            f"{rtol:.3e}; the committed elements agree and the rest of the "
            f"tensor does not"
        )
    else:
        reason = f"agrees within the calibrated tolerance for {claim.dtype}"

    return Verdict(
        ok=values.agrees and magnitudes.agrees and norm_error <= rtol,
        reason=reason, values=values, magnitudes=magnitudes,
        norm_error=norm_error,
    )
