# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one definition of each reported statistic: the signed axis is odd, the geomean is log-space and refuses
non-ratios, no-spread intervals say so, and the paired estimate, interval and p agree."""

import math

import numpy as np
import pytest

from hpcagent_bench import config
from hpcagent_bench.stats import significance, summary


def sign_flip(log_ratios: list[float] | np.ndarray) -> significance.Result:
    """The registered sign-flip paired test, named rather than configured."""
    return significance.paired(log_ratios, test="sign-flip")


def test_every_intervals_confidence_follows_statistics_alpha() -> None:
    """The level has one home: every interval reads ``1 - statistics.alpha`` at call time, not a literal 95%."""
    assert summary.default_confidence() == pytest.approx(0.95)
    with config.overridden("statistics.alpha", 0.1):
        assert summary.default_confidence() == pytest.approx(0.9)
        values = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]
        assert summary.bootstrap_ci(values).confidence == pytest.approx(0.9)
        assert summary.geomean_interval(values).confidence == pytest.approx(0.9)
        assert summary.mean_interval(values).confidence == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [(2.0, 1.0), (3.0, 2.0), (1.0, 0.0), (0.5, -1.0), (0.25, -3.0), (4.0, 3.0), (1.0 / 3.0, -2.0)],
)
def test_signed_axis_mapping(ratio: float, expected: float) -> None:
    assert summary.signed_change(ratio) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, -math.inf, math.nan])
def test_an_unmeasured_cell_is_not_no_change(bad: float) -> None:
    """0 is the exact value of "measured, and nothing changed". An absent measurement may not claim it."""
    assert math.isnan(summary.signed_change(bad))


@pytest.mark.parametrize("bad", [[], [2.0, 0.0], [2.0, -1.0], [2.0, math.nan], [2.0, math.inf]])
def test_geomean_refuses_what_is_not_a_set_of_ratios(bad: list[float]) -> None:
    """A zero or a negative is a MISSING measurement, not a slow one. Six copies of this function disagreed about
    that, and the one that clamped reported a catastrophic regression that never happened."""
    with pytest.raises(ValueError):
        summary.geomean(bad)


def test_geomean_asked_to_drop_skips_missing_measurements_and_has_none_for_an_empty_set() -> None:
    """``Unusable.DROP`` is the caller saying a zero, a negative or a non-finite entry is a missing measurement."""
    assert summary.geomean([2.0, 0.0, -1.0, math.nan, 8.0], unusable=summary.Unusable.DROP) == pytest.approx(4.0)
    assert math.isnan(summary.geomean([0.0, -1.0], unusable=summary.Unusable.DROP))
    assert math.isnan(summary.geomean([], unusable=summary.Unusable.DROP))
    with pytest.warns(UserWarning, match="not finite positive ratios"):
        kept = summary.usable_ratios([2.0, 0.0, -1.0, math.nan, 8.0], label="cell")
    assert kept.tolist() == [2.0, 8.0]
    # The valid case: the geomean is the ratio whose product matches.
    assert summary.geomean([2.0, 8.0]) == pytest.approx(4.0)
    assert summary.geomean([2.0, 0.5]) == pytest.approx(1.0)


@pytest.mark.parametrize("n", [1, 3, 5, 6])
def test_an_interval_is_withheld_below_six_values(n: int) -> None:
    """Below six values no interval can hold 95% (three values have ten distinct bootstrap resamples): the point
    stays, the ends are NaN, and it must not raise."""
    figure = summary.geomean_interval([1.0, 2.0, 4.0, 1.0, 2.0, 4.0][:n])
    assert figure.method == ("bootstrap-BCa" if n >= 6 else "underpowered")
    assert math.isfinite(figure.low) == (n >= 6) == math.isfinite(figure.high)
    if n >= 6:
        return
    interval = summary.geomean_ci([2.0, 4.0, 8.0, 1.0, 16.0][:n])
    assert (interval.n, interval.method) == (n, "underpowered")
    assert math.isfinite(interval.point)
    assert math.isnan(interval.low)
    assert math.isnan(interval.high)


def test_the_geomean_interval_is_the_95_percent_bca_bootstrap_and_reproducible() -> None:
    """Ratios 1,2,4,1,2,4: log2 values 0,1,2,0,1,2."""
    first = summary.geomean_ci([1.0, 2.0, 4.0, 1.0, 2.0, 4.0])
    assert (first.point, first.low, first.high) == pytest.approx((2.0, 2.0 ** (1 / 3), 2.0 ** (5 / 3)))
    assert first.method == "bootstrap-BCa"
    assert summary.geomean_ci([1.0, 2.0, 4.0, 1.0, 2.0, 4.0]) == first


def test_the_paired_geomean_is_an_exact_sign_flip_test() -> None:
    """Six log ratios 0, 1, 2, 0, 1, 2 (x ln 2), mean ln 2. Of the 64 sign vectors, a flipped mean as far from 0 as
    the observed one needs the four nonzero ratios to share a sign: 2 x 4 vectors (the two zeros flip freely)."""
    change = sign_flip([math.log(2.0) * value for value in (0, 1, 2, 0, 1, 2)])
    assert change.method == "sign-flip-exact"
    assert change.pvalue == pytest.approx(8 / 64)
    assert change.low == pytest.approx(0.0, abs=1e-11)
    assert change.high > 0.0


def test_a_cost_has_an_arithmetic_mean_with_its_own_interval() -> None:
    """Hoefler and Belli Rule 3: a cost is summarized by its arithmetic mean."""
    interval = summary.mean_interval([100.0, 200.0, 300.0, 400.0, 500.0, 10000.0])
    assert interval.point == pytest.approx(1916.6666666666667)
    assert interval.low < interval.point < interval.high
    assert summary.mean_interval([1.0, 2.0]).method == "underpowered"


def test_paired_geomean_is_the_geometric_mean_of_the_paired_ratios() -> None:
    """A setup comparison is reported as the geomean of its per-kernel ratios, so one kernel at 40x moves the
    estimate exactly as it moves that geomean."""
    ratios = [1.05, 1.1, 0.95, 1.2, 0.9, 1.15, 1.02, 40.0]
    change = sign_flip([math.log(ratio) for ratio in ratios])
    assert math.exp(change.estimate) == pytest.approx(summary.geomean(ratios))

    # The kernels that did not change stay: dropping their zero logs would report the change of the kernels that moved
    # as the setup's change.
    logs = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    unchanged = sign_flip(logs)
    assert (unchanged.n, summary.signs(logs).ties) == (6, 4)
    assert unchanged.estimate == pytest.approx(1.0 / 3.0)


@pytest.mark.parametrize("shift", [0.0, 0.1, 0.2, 0.35, 0.6])
def test_paired_geomean_interval_excludes_no_change_exactly_when_its_test_rejects(shift: float) -> None:
    """The interval and the p value are on the same mean log, so a reader cannot get a starred point whose interval
    crosses 1x, or an interval clear of 1x without a star."""
    change = sign_flip(np.random.default_rng(11).normal(shift, 0.5, 25))
    clear_of_zero = change.low > 0.0 or change.high < 0.0
    assert clear_of_zero == (change.pvalue < summary.default_alpha()), (change.low, change.high, change.pvalue)


@pytest.mark.parametrize(
    "logs",
    [[1.0, 2.0, 3.0, 4.0], [0.1] * (summary.MIN_INTERVAL_SAMPLES - 2) + [0.3]],
    ids=["four-pairs", "one-below-the-floor"],
)
def test_paired_change_withholds_interval_and_p_below_the_floor(logs: list[float]) -> None:
    """Below six pairs the two-sided test cannot reach 0.05 whatever the data says, so an interval would be
    decoration."""
    change = sign_flip(logs)
    assert change.method == "underpowered"
    assert math.isnan(change.low)
    assert math.isnan(change.high)
    assert math.isnan(change.pvalue)


def test_paired_geomean_without_spread_reports_no_test() -> None:
    """Every kernel changing by exactly the same ratio has no t statistic; a p of 0 or 1 there would enter a
    correction as a test that never ran."""
    change = sign_flip([0.2] * 8)
    assert change.method == "degenerate"
    assert change.estimate == pytest.approx(0.2)
    assert math.isnan(change.pvalue)
    assert math.isnan(change.low)
    assert math.isnan(change.high)


def test_paired_geomean_over_no_pairs_has_no_estimate() -> None:
    """An empty leg is not a 1x ratio: exp(0) would plot as no change."""
    change = sign_flip([])
    assert (change.n, change.method) == (0, "degenerate")
    assert math.isnan(change.estimate)


def test_a_cell_below_the_interval_floor_reports_its_median_without_an_interval() -> None:
    median, low, high, dropped = summary.median_ci([1.0, 2.0, 4.0], drop=False, min_n=summary.MIN_INTERVAL_SAMPLES)
    assert (median, dropped) == (2.0, 0)
    assert math.isnan(low)
    assert math.isnan(high)


def test_a_bootstrap_over_log_ratios_keeps_the_negative_values() -> None:
    """A log speedup below zero is a slow-down, not a broken timer reading; cleaning it away would move every
    interval of a regressing setup toward zero."""
    logs = [-1.0, -0.8, -0.6, -0.5, -0.4, -0.2, 0.1, 0.3]
    interval = summary.bootstrap_ci(logs, np.median, "median", n_resamples=999, method="percentile")
    assert interval.n == len(logs)
    assert interval.point == pytest.approx(-0.45)
    assert interval.low < interval.point < interval.high
