# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Distribution marks: the honest outcome of a body, a log KDE clamped to what was measured, and a bar whose width
is a physical length on the page."""

import math

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.collections import PolyCollection

from hpcagent_bench.stats import distribution, rules


def test_body_outcome_reports_every_honest_fallback() -> None:
    assert distribution.body_outcome([1.0, 1.0, 1.0], distribution.Body.VIOLIN, 2) == distribution.BodyOutcome(
        distribution.Body.VIOLIN, flat_bar=True, reason="constant column: a flat bar, not a KDE"
    )
    assert distribution.body_outcome([1.0, 2.0], distribution.Body.BOX, 6) == distribution.BodyOutcome(
        None, reason="2 sample(s) below statistics.min_interval_samples 6"
    )
    assert distribution.body_outcome([1.0, 2.0, 3.0], distribution.Body.BOX, 2).drawn
    with pytest.raises(ValueError, match="min_samples 0"):
        distribution.body_outcome([1.0], distribution.Body.POINT, 0)


def test_a_constant_column_draws_a_flat_bar_and_too_few_draw_nothing() -> None:
    fig, ax = plt.subplots()
    outcome = distribution.violin(ax, 0, [2.0] * 6, min_samples=6)
    assert outcome.flat_bar
    assert len(ax.collections) == 1
    assert ax.collections[0].get_segments()[0][:, 1].tolist() == [2.0, 2.0]
    fig, ax = plt.subplots()
    assert not distribution.violin(ax, 0, [1.0, 2.0], min_samples=6).drawn
    assert not ax.collections


def test_a_log_violin_stays_inside_the_observed_range() -> None:
    values = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    fig, ax = plt.subplots()
    assert distribution.violin(ax, 0, values, min_samples=6).body is distribution.Body.VIOLIN
    violin = next(artist for artist in ax.collections if isinstance(artist, PolyCollection))
    lows, highs = [], []
    for path in violin.get_paths():
        ys = path.vertices[:, 1]
        lows.append(float(ys.min()))
        highs.append(float(ys.max()))
    assert min(lows) >= min(values) - 1e-9
    assert max(highs) <= max(values) + 1e-9
    with pytest.raises(rules.FigureInputError, match="positive"):
        distribution.violin(plt.subplots()[1], 0, [0.0, 1.0, 2.0], min_samples=2)


def test_box_with_dots_draws_the_box_and_the_runs() -> None:
    fig, ax = plt.subplots()
    outcome = distribution.box_with_dots(ax, 0, [1.0, 2.0, 3.0, 4.0], min_samples=4)
    assert outcome.body is distribution.Body.BOX
    assert len(ax.lines) >= 3  # whiskers, caps, median
    assert any(len(collection.get_offsets()) == 4 for collection in ax.collections)


def test_a_bars_width_is_a_physical_length() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 2.0))
    ax.set_xlim(0.0, 6.0)
    rect = distribution.bar(ax, 1.0, 3.0, width_in=0.5)
    fig.canvas.draw()
    assert rect.get_window_extent().width / fig.dpi == pytest.approx(0.5, abs=1e-3)
    distribution.bar(ax, 2.0, 3.0, low=2.0, high=4.0, width_in=0.5)
    assert ax.collections[-1]  # the interval and its caps
    with pytest.raises(rules.FigureInputError, match="both low and high"):
        distribution.bar(ax, 3.0, 3.0, low=2.0)


def test_interval_marker_refuses_an_inverted_or_nonfinite_interval() -> None:
    ax = plt.subplots()[1]
    distribution.interval_marker(ax, 0, 1.0, 2.0)
    with pytest.raises(rules.FigureInputError, match="invalid interval"):
        distribution.interval_marker(ax, 0, 2.0, 1.0)
    with pytest.raises(rules.FigureInputError, match="invalid interval"):
        distribution.interval_marker(ax, 0, math.nan, 1.0)


def test_reference_lines_and_grid() -> None:
    ax = plt.subplots()[1]
    distribution.unity_line(ax)
    assert ax.lines[-1].get_ydata()[0] == 1.0
    distribution.baseline_line(ax, 2.0, axis="x")
    assert ax.lines[-1].get_xdata()[0] == 2.0
    with pytest.raises(ValueError, match="axis 'z'"):
        distribution.unity_line(ax, axis="z")
    distribution.grid(ax, "both")
    assert any(line.get_visible() for line in ax.yaxis.get_gridlines())
    with pytest.raises(ValueError, match="which 'diagonal'"):
        distribution.grid(ax, "diagonal")
