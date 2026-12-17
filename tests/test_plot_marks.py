# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The speedup figure's point, box and violin bodies draw the same estimate and interval, and a framework column
registered at runtime plots in its own slot's colour and marker."""

import dataclasses
import types

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.patches import Rectangle

from hpcagent_bench import vocabulary
from hpcagent_bench.stats import distribution, palette
from hpcagent_bench.stats.figures import efficacy, kernel_speedups, marks
from hpcagent_bench.stats.figures.efficacy import draw as _efficacy_draw
from hpcagent_bench.stats.figures.efficacy import layout as _efficacy_layout
from hpcagent_bench.stats.figures.efficacy import reduce as _efficacy_reduce
from hpcagent_bench.stats.figures.efficacy import Measure
from tests import test_plot_score_change as fixtures

# The facade is deliberately narrow; these tests reach into the three layers it is built from.
efficacy_figures = types.SimpleNamespace(
    **{**vars(_efficacy_reduce), **vars(_efficacy_layout), **vars(_efficacy_draw)}
)

#: Kernels per setup: past ``summary.MIN_INTERVAL_SAMPLES``, so every mark carries its interval.
KERNELS: int = 8


def synthetic_rows() -> list[efficacy.SetupRow]:
    """One (model, delivery) pair whose per-kernel speedups spread, so each interval has width."""
    control = fixtures.observation_rows(fixtures.BLIND_PAIR[1], 2.0, 100e3, kernels=KERNELS)
    treated = fixtures.observation_rows(fixtures.BLIND_PAIR[0], 4.0, 50e3, kernels=KERNELS)
    for row in control + treated:
        if row["row_kind"] == "submission":
            spread = 1.0 + 0.1 * int(str(row["kernel"])[1:])
            row["speedup"] = float(row["speedup"]) * spread  # pyright: ignore[reportArgumentType]
            row["native_ns"] = float(row["baseline_ns"]) / float(row["speedup"])  # pyright: ignore[reportArgumentType]
    frame = fixtures.plot.pair_frame(pd.DataFrame(control + treated), [fixtures.BLIND_PAIR], "no-score-tool")
    return efficacy_figures.setup_rows(frame)


def drawn_speedup_row(body: distribution.Body) -> tuple[list[efficacy.SetupRow], plt.Axes, efficacy.FigureConfig]:
    """The speedup row of :func:`synthetic_rows` drawn with ``body``, intervals never cut."""
    rows = synthetic_rows()
    config = dataclasses.replace(efficacy.DEFAULT_CONFIG, body=body, interval_reach=2.0**20)
    unused_fig, ax = plt.subplots()
    efficacy_figures.draw_measure_row(ax, rows, Measure.SPEEDUP, "s", {}, config)
    return rows, ax, config


def expected_intervals(rows: list[efficacy.SetupRow], config: efficacy.FigureConfig) -> list[tuple[float, ...]]:
    """``(x, low, high)`` of every setup's speedup CI, at the x it is drawn at."""
    out: list[tuple[float, ...]] = []
    for x, row in zip(efficacy_figures.column_x(rows), rows, strict=True):
        for point, dodge in ((row.control, -config.dodge), (row.treated, config.dodge)):
            unused_value, low, high = efficacy_figures.measure_value(point, Measure.SPEEDUP)
            out.append((x + dodge, low, high))
    return sorted(out)


def drawn_intervals(ax: plt.Axes) -> list[tuple[float, ...]]:
    """``(x, low, high)`` of every vertical interval line on ``ax``."""
    segments = [seg for coll in ax.collections if isinstance(coll, LineCollection) for seg in coll.get_segments()]
    return sorted((float(s[0][0]), float(min(s[:, 1])), float(max(s[:, 1]))) for s in segments if s[0][0] == s[1][0])


def flat(pairs: list[tuple[float, ...]]) -> list[float]:
    """``pairs`` as one flat list, which ``pytest.approx`` compares element by element."""
    return [float(value) for pair in pairs for value in pair]


def test_violin_is_the_default_at_every_public_configuration_layer() -> None:
    """The body is config-owned; there is no command-line mark knob and no bar body any more."""
    assert efficacy.DEFAULT_CONFIG.body is distribution.Body.VIOLIN
    assert efficacy.DEFAULT_CONFIG.comparison is distribution.ComparisonMode.ABSOLUTE
    assert efficacy.PAPER_CONFIG.body is distribution.Body.VIOLIN


def test_the_point_body_draws_a_marker_at_each_estimate_and_its_ci_as_the_error_bar() -> None:
    rows, ax, config = drawn_speedup_row(distribution.Body.POINT)
    expected = expected_intervals(rows, config)
    assert all(high > low for unused_x, low, high in expected), expected
    assert flat(drawn_intervals(ax)) == pytest.approx(flat(expected))
    values = sorted(
        efficacy_figures.measure_value(point, Measure.SPEEDUP)[0]
        for row in rows for point in (row.control, row.treated)
    )
    offsets = [tuple(o) for c in ax.collections if isinstance(c, PathCollection) for o in c.get_offsets()]
    assert sorted({y for unused_x, y in offsets}) == pytest.approx(values)
    assert not [patch for patch in ax.patches if isinstance(patch, Rectangle) and patch.get_width() < 1.0]


def test_the_box_body_draws_one_box_per_estimate_and_keeps_the_same_interval() -> None:
    """``Mark.BAR`` is gone; the spread body is a box over the samples, with the same CI on top."""
    rows, ax, config = drawn_speedup_row(distribution.Body.BOX)
    assert flat(drawn_intervals(ax)) == pytest.approx(flat(expected_intervals(rows, config)))
    boxes = sorted(
        patch.get_path().get_extents().x0 + patch.get_path().get_extents().width / 2.0
        for patch in ax.patches
        if patch.get_path().get_extents().width == pytest.approx(config.bar_width)
    )
    expected = sorted(
        x + dodge
        for x, row in zip(efficacy_figures.column_x(rows), rows, strict=True)
        for dodge in (-config.dodge, config.dodge)
    )
    assert boxes == pytest.approx(expected)


def test_the_violin_body_keeps_each_estimate_and_ci_and_uses_the_bar_body_width() -> None:
    rows, ax, config = drawn_speedup_row(distribution.Body.VIOLIN)
    assert flat(drawn_intervals(ax)) == pytest.approx(flat(expected_intervals(rows, config)))
    values = sorted(
        efficacy_figures.measure_value(point, Measure.SPEEDUP)[0]
        for row in rows for point in (row.control, row.treated)
    )
    offsets = [tuple(o) for c in ax.collections if isinstance(c, PathCollection) for o in c.get_offsets()]
    assert sorted({y for unused_x, y in offsets}) == pytest.approx(values)
    bodies = [collection for collection in ax.collections if isinstance(collection, PolyCollection)]
    assert len(bodies) == 2 * len(rows)
    for body in bodies:
        vertices = np.concatenate([path.vertices for path in body.get_paths()])
        assert np.ptp(vertices[:, 0]) == pytest.approx(config.bar_width)
    samples = [sample for row in rows for point in (row.control, row.treated) for sample in point.x_samples]
    assert ax.get_ylim()[0] <= min(samples)
    assert ax.get_ylim()[1] >= max(samples)


@pytest.mark.parametrize(
    "samples",
    [(), (1.0, 2.0), (2.0, 2.0, 2.0)],
    ids=["empty", "two-samples", "constant"],
)
def test_a_violin_without_enough_spread_still_draws_its_marker_and_interval(samples: tuple[float, ...]) -> None:
    fig, ax = plt.subplots()
    estimate = marks.Estimate(0.0, 1.0, 0.5, 1.5, samples)
    look = palette.Look("#1f77b4", "o")
    line = marks.IntervalStyle(1.0, "-", 2.0)
    drawn = marks.draw_estimate(ax, estimate, look, True, distribution.Body.VIOLIN, line)
    assert drawn == pytest.approx((0.5, 1.5))
    assert not [collection for collection in ax.collections if isinstance(collection, PolyCollection)]
    offsets = [
        tuple(offset)
        for collection in ax.collections
        if isinstance(collection, PathCollection)
        for offset in collection.get_offsets()
    ]
    assert offsets == [(0.0, 1.0), (0.0, 1.0)]  # ``point_mark``'s white underlay, then its marker
    assert len(drawn_intervals(ax)) == 1


def test_a_framework_column_registered_at_runtime_gets_its_own_look_and_plots() -> None:
    key = "plugin_column_under_test"
    shipped = vocabulary.FRAMEWORKS.keys()
    entry = dataclasses.replace(vocabulary.FRAMEWORKS[shipped[-1]], display="Plugin Column", column=None, flavor=None)
    vocabulary.FRAMEWORKS.add(key, entry)
    try:
        look = palette.look("frameworks", key)
        assert look == palette.slot_look(vocabulary.FRAMEWORKS.slot(key) or 0)
        assert look.colour != palette.control_color()
        assert look not in {palette.look("frameworks", other) for other in shipped}
        canon = pd.DataFrame(
            [{"run": "r1", "column": column, "kernel": kernel, "median_ms": ms, "validated": 1}
             for column, kernel, ms in (("numba", "k1", 100.0), ("numba", "k2", 200.0),
                                        (key, "k1", 50.0), (key, "k2", 40.0))]
        )  # fmt: skip
        (row,) = kernel_speedups.kernel_rows(canon, None, ["k1", "k2"], [key], baseline="numba")
        assert (row.color, row.marker) == (look.colour, look.marker)
        fig = kernel_speedups.kernel_figure([row], ["k1", "k2"], baseline="numba")
        colours = {
            tuple(np.round(face, 6))
            for ax in fig.axes for coll in ax.collections if isinstance(coll, PathCollection)
            for face in coll.get_facecolors()
        }  # fmt: skip
        assert tuple(np.round(plt.matplotlib.colors.to_rgba(look.colour), 6)) in colours
    finally:
        vocabulary.FRAMEWORKS.entries.pop(key)
        vocabulary.FRAMEWORKS.orders.pop(key)


def test_a_slot_past_the_palette_changes_marker_not_to_grey() -> None:
    hues = len(palette.hues())
    first, wrapped = palette.slot_look(3), palette.slot_look(3 + hues)
    assert first.colour == wrapped.colour
    assert first.marker != wrapped.marker
    assert palette.slot_look(10**6).colour in palette.hues()
