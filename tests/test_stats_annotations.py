# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Text around a figure is placed from the axes it labels, in Title Case, and never on a guessed fraction."""

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt

from hpcagent_bench.stats import annotations


def test_below_puts_one_title_cased_label_under_each_point() -> None:
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.set_xlim(-1.0, 3.0)
    row = annotations.below(ax, fig, [(0.0, "no score"), (2.0, "CPF tool")])
    assert [text.get_text() for text in row] == ["No Score", "CPF Tool"]
    assert all(text.get_ha() == "center" for text in row)
    fig.canvas.draw()
    assert all(text.get_window_extent().y1 < ax.get_window_extent().y0 for text in row)
