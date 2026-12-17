# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One rate row in percent units: efficacy's solve rate and kernel-runs' rate share the same chrome."""

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pytest

from hpcagent_bench.stats import rate_row, rules


def test_rate_labels_are_percent_and_refuse_out_of_range_fractions() -> None:
    assert rate_row.rate_label(0.0) == "0%"
    assert rate_row.rate_label(0.125) == "12%"
    assert rate_row.rate_label(1.0) == "100%"
    with pytest.raises(rules.FigureInputError, match="outside"):
        rate_row.rate_label(1.5)


def test_the_rate_axis_uses_the_shared_ticks() -> None:
    ax = plt.subplots()[1]
    rate_row.rate_axis(ax, "success rate")
    assert ax.get_ylim() == (0.0, 100.0)
    assert list(ax.get_yticks()) == list(rate_row.RATE_TICKS)
    assert ax.get_ylabel() == "Success Rate"
    with pytest.raises(ValueError, match="one tick"):
        rate_row.rate_axis(ax, ticks=())


def test_rate_marks_pair_one_label_with_each_position() -> None:
    ax = plt.subplots()[1]
    marks = rate_row.rate_marks(ax, [0, 1], [0.2, 0.8])
    assert [mark.get_text() for mark in marks] == ["20%", "80%"]
    with pytest.raises(rules.FigureInputError, match="positions"):
        rate_row.rate_marks(ax, [0, 1], [0.5])
