"""Noticing that a pre-training run has gone wrong, before it wastes a week.

D21's first workload is pre-training from scratch, and every published run of
that kind reports needing this. PaLM saw about twenty loss spikes. OPT-175B took
**35+ manual restarts** and cycled 100+ hosts over two months. GLM-130B shipped an
embedding-gradient-shrink fix and *still* diverged three times late in training.
OLMo 2 traced its divergences to documents containing 32 or more repeated n-grams.
A LoRA run does not need any of this: it is short, low learning rate, and a
diverged one costs an hour.

## The rule, and why it is two rules

**Non-finite loss fires immediately, at any step.** A NaN or Inf is not a large
number, it is the absence of one, and every subsequent gradient it touches becomes
NaN as well. There is no warmup during which that is acceptable and no threshold
it needs to clear.

**A finite loss fires at `threshold` times the EMA and `min_rise` above it**,
and only after `warmup` steps. Early training legitimately moves fast - the first steps of a from-scratch
run fall from `ln(vocab)` towards single digits - so a ratio test applied there
fires on ordinary progress. Warmup is not a nicety; without it the detector is
noise.

**The ratio alone is not a spike at a small loss.** Measured on the pilot
(job `15955223842d`, LoRA on SmolLM2-1.7B, 2026-11-03): with the loss near 0.005
the ratio test rewound the job four times in 1,500 steps, on losses of 0.025 to
0.085 against EMAs of 0.004 to 0.021. Each was three times its baseline and none
was a twentieth of a nat above it: noise, and each cost a restart and 200 skipped
steps. The spikes the published runs describe rise by nats, so a step must also
rise `min_rise` above the EMA. At the losses pre-training sees, three times the
EMA is already several nats above it, so this changes nothing there.

## What PaLM found, which shapes the response and not the detection

Their mitigation was to rewind ~100 steps and skip the 200-500 batches around the
spike. The reason it works is the finding underneath it: **re-running the same
batches from a different, earlier checkpoint did not spike.** So a spike is a
property of *(this data, this parameter state)* rather than of the data alone,
which means rewinding is the part that matters and skipping is insurance. It also
means a detector that blamed a batch and blocklisted it would be wrong about its
own evidence.

## What this deliberately does not do

It does not detect **slow divergence** - OLMo 2's "slow growth in the magnitude of
the gradient norm over the training run", which shows up as a rising floor rather
than a spike, and which they caught with a spike score over a 1000-step rolling
window. A ratio against an EMA cannot see it, because the EMA rises with the
floor. That wants a separate test and is not this one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# How much of the EMA is the newest point. 0.1 gives a half-life of about seven
# steps: fast enough to track real progress, slow enough that one bad step does
# not drag the baseline up to meet itself and hide the next one.
ALPHA = 0.1

# A spike is this many times the running mean. The published runs do not agree on
# a number because it depends on the loss scale, so this is a default and not a
# law; 3x is comfortably above ordinary step-to-step variance and below anything
# a healthy run produces.
THRESHOLD = 3.0

# Steps before a ratio test is allowed to fire. From-scratch training falls from
# ln(vocab) - about 11.7 for a 128k vocabulary - to single digits within a few
# hundred steps, and a ratio test applied to that fires on ordinary progress.
WARMUP = 50

# How far above the EMA, in nats, a step must also be. A ratio means nothing at a
# loss near zero: 0.012 against 0.004 is three times and a rounding error.
MIN_RISE = 1.0


@dataclass(frozen=True)
class Spike:
    """What fired, and the evidence for it."""

    step: int
    loss: float
    ema: float
    reason: str        # "not finite" or "above threshold"

    def as_json(self) -> dict[str, Any]:
        return {
            "step": self.step,
            # `None` rather than NaN: JSON has no NaN, and `json.dumps` emits a
            # bare `NaN` token that strict parsers on the other side refuse.
            "loss": None if not math.isfinite(self.loss) else round(self.loss, 6),
            "ema": round(self.ema, 6) if math.isfinite(self.ema) else None,
            "reason": self.reason,
        }


@dataclass
class SpikeDetector:
    """An EMA of the loss, and a rule for when a step is not like the others."""

    threshold: float = THRESHOLD
    warmup: int = WARMUP
    alpha: float = ALPHA
    min_rise: float = MIN_RISE
    ema: float = field(default=0.0)
    seen: int = field(default=0)

    def __post_init__(self) -> None:
        if self.threshold <= 1.0:
            raise ValueError(f"threshold must exceed 1, got {self.threshold}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")

    def observe(self, step: int, loss: float) -> Spike | None:
        """Fold one step in. Returns a `Spike` if this step is one.

        A spiking step is **not** folded into the EMA. Letting it in raises the
        baseline by roughly `alpha * threshold`, so the next spike has to be
        larger to be seen and a run that is diverging steadily walks its own
        detector upwards until nothing fires.
        """
        if not math.isfinite(loss):
            # No warmup and no threshold. A NaN is not a large number, it is the
            # absence of one, and it propagates to every gradient it touches.
            return Spike(step=step, loss=loss, ema=self.ema, reason="not finite")

        self.seen += 1
        if self.seen == 1:
            self.ema = loss
            return None
        if self.seen <= self.warmup:
            self._fold(loss)
            return None
        if loss > self.threshold * self.ema and loss - self.ema > self.min_rise:
            return Spike(step=step, loss=loss, ema=self.ema, reason="above threshold")
        self._fold(loss)
        return None

    def _fold(self, loss: float) -> None:
        self.ema = self.alpha * loss + (1.0 - self.alpha) * self.ema

    def reset(self) -> None:
        """Forget everything. Used after a rollback.

        The EMA describes a parameter state that no longer exists: the run has
        been rewound to an earlier checkpoint, and the losses either side of that
        boundary are not one series. Carrying the old baseline across would
        compare the new state's loss against the old state's mean, and the first
        few steps after a rewind would look like a spike.
        """
        self.ema = 0.0
        self.seen = 0

    def as_json(self) -> dict[str, Any]:
        return {"ema": self.ema, "seen": self.seen,
                "threshold": self.threshold, "warmup": self.warmup,
                "alpha": self.alpha, "min_rise": self.min_rise}

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> SpikeDetector:
        d = cls(
            threshold=float(raw.get("threshold", THRESHOLD)),
            warmup=int(raw.get("warmup", WARMUP)),
            alpha=float(raw.get("alpha", ALPHA)),
            min_rise=float(raw.get("min_rise", MIN_RISE)),
        )
        d.ema = float(raw.get("ema", 0.0))
        d.seen = int(raw.get("seen", 0))
        return d
