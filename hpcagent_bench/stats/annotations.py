# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Text placed around a figure: point-offset rows below an axis, captions, group headers and the one legend strip.

Every placement is measured against the axes it belongs to, never a fraction guessed from the canvas, so a
longer label cannot be clipped by the save-time tight crop.
"""

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Annotation
from matplotlib.transforms import offset_copy

from hpcagent_bench.stats import labels, theme

__all__ = ["annotation_row", "below", "figure_legend_strip", "group_headers", "row_caption"]


def below(ax: Axes, fig: Figure, points: Sequence[tuple[float, str]], pad_pt: float = 4.0) -> list[Annotation]:
    """One annotation per ``(x, text)``, in a row ``pad_pt`` below the x axis. The offset is in points on the
    figure, so it stays the same distance no matter how tall the panel is."""
    if pad_pt < 0.0:
        raise ValueError(f"annotation pad {pad_pt} is negative")
    transform = offset_copy(ax.get_xaxis_transform(), fig=fig, x=0.0, y=-pad_pt, units="points")
    row = [
        ax.annotate(labels.title_case(text), xy=(x, 0.0), xycoords=transform, ha="center", va="top", annotation_clip=False)
        for x, text in points
    ]  # fmt: skip
    return row


def annotation_row(ax: Axes, texts: Sequence[str], y: float, pad_pt: float = 3.0) -> list[Annotation]:
    """Evenly spaced annotations on one data row ``y``, each ``pad_pt`` above its point."""
    if not texts:
        return []
    transform = offset_copy(ax.transData, fig=ax.get_figure(root=True), x=0.0, y=pad_pt, units="points")
    xs = (index - (len(texts) - 1) / 2.0 for index in range(len(texts)))
    return [
        ax.annotate(labels.title_case(text), xy=(x, y), xycoords=transform, ha="center", va="bottom")
        for x, text in zip(xs, texts, strict=True)
    ]


def row_caption(ax: Axes, text: str, pad_pt: float = 3.0) -> Annotation:
    """A chart caption above the frame (never inside the data), in the faint ink."""
    transform = offset_copy(ax.get_xaxis_transform(), fig=ax.get_figure(root=True), x=0.0, y=pad_pt, units="points")
    return ax.annotate(
        labels.title_case(text), xy=(0.5, 1.0), xycoords=transform, ha="center", va="bottom",
        color=theme.chrome().faint, annotation_clip=False,
    )  # fmt: skip


def group_headers(ax: Axes, headers: Sequence[tuple[str, int]], y: float = 1.02) -> list[Annotation]:
    """A header over each group of columns: ``(name, span)`` centres the name over ``span`` column slots starting
    at the current position; a non-positive span is refused rather than placing a header off-canvas."""
    placed: list[Annotation] = []
    column = 0
    for name, span in headers:
        if span <= 0:
            raise ValueError(f"group {name!r} span {span} is not positive")
        centre = column + (span - 1) / 2.0
        placed.append(
            ax.annotate(
                labels.title_case(name),
                xy=(centre, y),
                xycoords=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                annotation_clip=False,
            )
        )
        column += span
    return placed


def figure_legend_strip(fig: Figure, handles: Sequence[object], ncol: int = 0) -> object:
    """The one framed legend strip under the whole figure, wrapped to its width."""
    if not handles:
        raise ValueError("a legend strip needs at least one handle")
    return fig.legend(
        handles=list(handles), loc="lower center", ncol=ncol or min(len(handles), 5),
        frameon=False, fontsize=theme.tier("print").legend_pt,
    )  # fmt: skip
