# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one primitive that draws a point estimate with its interval, and the forms it can take.

The three old mark enums are gone: a body is :class:`hpcagent_bench.stats.distribution.Body` and a comparison
is :class:`hpcagent_bench.stats.distribution.ComparisonMode`. A body never changes what it draws silently.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple, cast

import matplotlib.collections
import numpy as np
from matplotlib.axes import Axes
from matplotlib.typing import LineStyleType

from hpcagent_bench.stats import distribution, style
from hpcagent_bench.stats.palette import Look, darken

__all__ = [
    "BAR_INTERVAL_DARKEN",
    "Estimate",
    "IntervalStyle",
    "draw_estimate",
    "draw_interval",
    "draw_violin",
    "violin_values",
]


#: How many lightness steps (:func:`~hpcagent_bench.stats.palette.darken`) darker an interval over a filled body is.
BAR_INTERVAL_DARKEN: int = 2


class Estimate(NamedTuple):
    """One drawn point estimate and its interval, in axis units (``low``/``high`` NaN: no interval), plus the
    samples behind its optional violin."""

    x: float
    value: float
    low: float
    high: float
    samples: tuple[float, ...] = ()


class IntervalStyle(NamedTuple):
    """How an interval line is drawn: its weight, dash, opacity and the size of the arrowhead at a cut end."""

    width: float
    linestyle: LineStyleType
    cap_pt: float
    alpha: float = 0.75


def draw_interval(
    ax: Axes, x: float, low: float, high: float, bounds: tuple[float, float], colour: str, line: IntervalStyle
) -> tuple[float, float]:
    """An interval as a vertical line cut to ``bounds``, with an arrowhead in ``colour`` at each cut end; returns
    the ends drawn."""
    bottom, top = max(low, bounds[0]), min(high, bounds[1])
    ax.vlines(x, bottom, top, color=colour, linewidth=line.width, alpha=line.alpha, linestyles=line.linestyle,
              zorder=style.CONNECTOR_Z)  # fmt: skip
    for cut, end, marker in ((low < bounds[0], bottom, "v"), (high > bounds[1], top, "^")):
        if cut:
            ax.plot([x], [end], marker=marker, markersize=line.cap_pt * 1.6, color=colour,
                    linestyle="none", clip_on=False, zorder=style.CONNECTOR_Z)  # fmt: skip
    return bottom, top


def violin_values(samples: Sequence[float], *, log10: bool = False, min_samples: int = 3) -> np.ndarray:
    """The finite samples a KDE can draw, in density coordinates: log10-transformed when ``log10`` is true.
    Fewer than ``min_samples`` values and a constant population have no density and return an empty array."""
    values = np.asarray(samples, dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0.0)] if log10 else values[np.isfinite(values)]
    values = np.log10(values) if log10 else values
    if values.size < min_samples or np.ptp(values) == 0.0:
        return np.empty(0, dtype=np.float64)
    return values


def draw_violin(
    ax: Axes,
    samples: Sequence[float],
    x: float,
    colour: str,
    width: float,
    *,
    log10: bool = False,
    min_samples: int = 3,
    alpha: float = 0.22,
    line_width: float = 0.6,
) -> None:
    """A violin of ``samples`` at ``x``, optionally estimated over their log10 values for a raw-value log axis;
    no body below ``min_samples`` or for a constant population."""
    values = violin_values(samples, log10=log10, min_samples=min_samples)
    if values.size == 0:
        return
    parts = ax.violinplot([values], positions=[x], widths=width, showextrema=False)
    for body in cast("list[matplotlib.collections.PolyCollection]", parts["bodies"]):
        if log10:
            for path in body.get_paths():
                vertices = np.asarray(path.vertices, dtype=np.float64)
                vertices[:, 1] = np.power(10.0, vertices[:, 1])
                path.vertices = vertices
        body.set(facecolor=colour, edgecolor=colour, alpha=alpha, linewidth=line_width, zorder=style.FILL_Z)


def draw_estimate(
    ax: Axes,
    estimate: Estimate,
    look: Look,
    filled: bool,
    body: distribution.Body,
    line: IntervalStyle,
    *,
    bounds: tuple[float, float] = (-math.inf, math.inf),
    size: float = 74.0,
    width: float = 0.24,
    base: float = 0.0,
    log10: bool = False,
) -> tuple[float, float]:
    """``estimate`` drawn as ``body`` in ``look``, with its interval (when both ends are finite) cut to
    ``bounds``. A :class:`~hpcagent_bench.stats.distribution.Body.POINT` is a marker,
    :class:`~hpcagent_bench.stats.distribution.Body.VIOLIN` adds a density behind it, and
    :class:`~hpcagent_bench.stats.distribution.Body.BOX` draws the samples as a box. There is no bar body.
    Returns the interval ends drawn, NaN when none is."""
    drawn = (math.nan, math.nan)
    if math.isfinite(estimate.low) and math.isfinite(estimate.high):
        ink = look.colour if body is not distribution.Body.BOX else darken(look.colour, BAR_INTERVAL_DARKEN)
        drawn = draw_interval(ax, estimate.x, estimate.low, estimate.high, bounds, ink, line)
    if not math.isfinite(estimate.value):
        return drawn
    if body is distribution.Body.VIOLIN:
        draw_violin(ax, estimate.samples, estimate.x, look.colour, width, log10=log10)
    elif body is distribution.Body.BOX and estimate.samples:
        parts = ax.boxplot(
            np.asarray(estimate.samples, dtype=float),
            positions=[estimate.x],
            widths=width,
            showfliers=False,
            patch_artist=True,
        )
        for box in parts["boxes"]:
            box.set(facecolor="none", edgecolor=look.colour)
        for part in ("whiskers", "caps", "medians"):
            for item in parts[part]:
                item.set(color=look.colour)
    style.point_mark(ax, estimate.x, estimate.value, look.colour, look.marker, filled, size=size)
    return drawn
