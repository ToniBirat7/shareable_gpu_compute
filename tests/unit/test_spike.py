"""Loss-spike detection (D21, step 3)."""

from __future__ import annotations

import json
import math

import pytest

from daemon.scheduler.spike import SpikeDetector


def _run(d, losses, start=0):
    return [d.observe(start + i, v) for i, v in enumerate(losses)]


def test_a_steady_run_never_fires():
    d = SpikeDetector(warmup=5)
    fired = _run(d, [2.0, 2.01, 1.99, 2.02, 1.98] * 20)
    assert not any(fired)


def test_a_spike_above_the_threshold_fires():
    d = SpikeDetector(warmup=5)
    _run(d, [2.0] * 20)
    got = d.observe(20, 7.0)
    assert got is not None
    assert got.reason == "above threshold"
    assert got.step == 20 and got.loss == 7.0
    assert got.ema == pytest.approx(2.0, abs=1e-6)


def test_just_under_the_threshold_does_not_fire():
    """And a near miss legitimately moves the baseline, so the pair needs two
    detectors: after absorbing 5.99 the EMA is 2.4 and the bar is 7.2."""
    under = SpikeDetector(warmup=5)
    _run(under, [2.0] * 20)
    assert under.observe(20, 5.99) is None       # 3 x 2.0 = 6.0
    assert under.ema == pytest.approx(2.399, abs=1e-3)

    over = SpikeDetector(warmup=5)
    _run(over, [2.0] * 20)
    assert over.observe(20, 6.01) is not None


def test_a_tripled_loss_near_zero_is_not_a_spike():
    """The pilot's four false rollbacks (job 15955223842d): a LoRA run at a loss
    near 0.005 tripled its EMA on noise. Three times, and not a twentieth of a nat."""
    d = SpikeDetector(warmup=5)
    _run(d, [0.004, 0.005, 0.0045] * 20)
    for loss in (0.025, 0.065, 0.085):
        assert d.observe(100, loss) is None


def test_a_small_loss_that_jumps_by_nats_still_fires():
    d = SpikeDetector(warmup=5)
    _run(d, [0.01] * 20)
    got = d.observe(20, 1.2)
    assert got is not None and got.reason == "above threshold"


def test_nan_and_inf_fire_immediately_at_any_step():
    """A NaN is not a large number, it is the absence of one, and it propagates
    to every gradient it touches. No warmup applies."""
    for bad in (float("nan"), float("inf"), float("-inf")):
        d = SpikeDetector(warmup=1000)
        got = d.observe(0, bad)              # step zero, deep inside warmup
        assert got is not None, bad
        assert got.reason == "not finite"


def test_warmup_suppresses_the_ratio_test_and_only_that():
    """From-scratch loss falls from ln(vocab) to single digits early, so a ratio
    test applied there fires on ordinary progress."""
    d = SpikeDetector(warmup=50)
    assert not any(_run(d, [11.7, 9.0, 7.0, 5.0, 4.0, 3.0, 2.5]))
    # ...but a NaN during warmup still fires.
    assert d.observe(99, float("nan")) is not None


def test_a_from_scratch_descent_does_not_fire():
    """The real shape: ln(128256) = 11.76 falling steeply. A detector that fires
    here is worse than none, because every run trips it in its first minute."""
    d = SpikeDetector()
    losses = [11.76 * math.exp(-i / 40) + 1.8 for i in range(400)]
    assert not any(_run(d, losses))


def test_a_spiking_step_is_not_folded_into_the_baseline():
    """Letting it in raises the EMA by about alpha*threshold, so the next spike
    has to be larger to be seen and a steadily diverging run walks its own
    detector upwards until nothing fires."""
    d = SpikeDetector(warmup=5)
    _run(d, [2.0] * 20)
    before = d.ema
    d.observe(20, 100.0)
    assert d.ema == pytest.approx(before, abs=1e-9)
    # So a second spike of the same size still fires.
    assert d.observe(21, 100.0) is not None


def test_repeated_spikes_keep_firing():
    d = SpikeDetector(warmup=5)
    _run(d, [1.0] * 20)
    assert all(d.observe(20 + i, 50.0) is not None for i in range(5))


def test_a_gradual_rise_is_absorbed_and_that_is_documented():
    """The known blind spot: a rising floor moves the EMA with it. OLMo 2 caught
    this with a spike score over a 1000-step window, which is a different test
    and is not this one."""
    d = SpikeDetector(warmup=5)
    creep = [2.0 * (1.02 ** i) for i in range(200)]
    assert not any(_run(d, creep))
    assert d.ema > 50, "the baseline followed the drift, as expected"


def test_reset_forgets_a_parameter_state_that_no_longer_exists():
    """After a rewind the losses either side are not one series. Carrying the old
    baseline would make the first steps after a rollback look like a spike."""
    d = SpikeDetector(warmup=2)
    _run(d, [0.5] * 30)
    assert d.observe(30, 2.0) is not None     # 4x the 0.5 baseline
    d.reset()
    assert d.ema == 0.0 and d.seen == 0
    assert d.observe(0, 2.0) is None          # first step after a rewind


def test_the_first_step_seeds_the_baseline_rather_than_firing():
    d = SpikeDetector()
    assert d.observe(0, 9.9) is None
    assert d.ema == 9.9


def test_a_nonsense_configuration_is_refused():
    with pytest.raises(ValueError, match="threshold"):
        SpikeDetector(threshold=1.0)
    with pytest.raises(ValueError, match="alpha"):
        SpikeDetector(alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        SpikeDetector(alpha=1.5)


def test_state_round_trips():
    d = SpikeDetector(threshold=4.0, warmup=7, alpha=0.2)
    _run(d, [3.0] * 20)
    back = SpikeDetector.from_json(d.as_json())
    assert back.as_json() == d.as_json()
    assert back.observe(20, 3.0) is None
    assert back.observe(21, 99.0) is not None


def test_a_spike_serialises_without_a_bare_nan_token():
    """`json.dumps` emits a bare NaN, which strict parsers on the other side
    refuse - and this crosses the wire to the orchestrator."""
    d = SpikeDetector()
    got = d.observe(3, float("nan"))
    assert got is not None
    blob = json.dumps(got.as_json())
    assert "NaN" not in blob and "Infinity" not in blob
    assert json.loads(blob)["loss"] is None
    assert json.loads(blob)["reason"] == "not finite"
