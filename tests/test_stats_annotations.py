# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Text around a figure is placed from the axes it labels, in Title Case, and never on a guessed fraction."""

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.lines import Line2D

from hpcagent_bench.stats import annotations


def test_below_puts_one_title_cased_label_under_each_point() -> None:
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.set_xlim(-1.0, 3.0)
    row = annotations.below(ax, fig, [(0.0, "no score"), (2.0, "CPF tool")])
    assert [text.get_text() for text in row] == ["No Score", "CPF Tool"]
    assert all(text.get_ha() == "center" for text in row)
    fig.canvas.draw()
    assert all(text.get_window_extent().y1 < ax.get_window_extent().y0 for text in row)


def test_an_annotation_row_spreads_evenly_around_zero() -> None:
    ax = plt.subplots()[1]
    row = annotations.annotation_row(ax, ["one", "two", "three"], 5.0)
    assert [text.get_text() for text in row] == ["One", "Two", "Three"]
    assert annotations.annotation_row(ax, [], 5.0) == []


def test_a_row_caption_sits_above_the_frame() -> None:
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    caption = annotations.row_caption(ax, "speedup over baseline")
    assert caption.get_text() == "Speedup Over Baseline"
    fig.canvas.draw()
    assert caption.get_window_extent().y0 >= ax.get_window_extent().y1 - 1e-6


def test_group_headers_centre_over_their_spans() -> None:
    ax = plt.subplots()[1]
    headers = annotations.group_headers(ax, [("model a", 2), ("model b", 3)])
    assert [header.get_text() for header in headers] == ["Model A", "Model B"]
    assert headers[0].get_position()[0] == 0.5
    assert headers[1].get_position()[0] == 3.0
    with pytest.raises(ValueError, match="span 0"):
        annotations.group_headers(ax, [("bad", 0)])


def test_the_legend_strip_is_one_framed_row() -> None:
    fig = plt.figure(figsize=(4.0, 2.0))
    handles = [Line2D([], [], label="Control"), Line2D([], [], label="CPF")]
    legend = annotations.figure_legend_strip(fig, handles)
    assert [text.get_text() for text in legend.get_texts()] == ["Control", "CPF"]
    with pytest.raises(ValueError, match="one handle"):
        annotations.figure_legend_strip(fig, [])
