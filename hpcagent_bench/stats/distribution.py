# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The marks a figure uses to show a distribution and its uncertainty.

Three bodies (a point, a box-plus-dots, a violin) and one comparison mode (absolute or relative) replace the
three enums the builder modules used to carry. A body never silently changes what it draws: a constant column
becomes a flat bar and a sample too small for any body draws nothing, each reported in a typed
:class:`BodyOutcome` with the reason.
"""

import dataclasses
import enum
import math
from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes

from hpcagent_bench.stats import rules, theme

__all__ = [
    "Body",
    "BodyOutcome",
    "ComparisonMode",
    "bar",
    "baseline_line",
    "body_outcome",
    "box_with_dots",
    "grid",
    "interval_marker",
    "unity_line",
    "violin",
]


class Body(enum.Enum):
    """How a cell's runs are drawn."""

    POINT = "point"
    BOX = "box"
    VIOLIN = "violin"


class ComparisonMode(enum.Enum):
    """Whether the numbers are raw measurements or ratios to a baseline."""

    ABSOLUTE = "absolute"
    RELATIVE = "relative"


@dataclasses.dataclass(frozen=True, slots=True)
class BodyOutcome:
    """What was actually drawn: ``body`` is ``None`` for too few samples, ``flat_bar`` marks a constant column."""

    body: Body | None
    flat_bar: bool = False
    reason: str = ""

    @property
    def drawn(self) -> bool:
        """Whether any body mark reached the axes."""
        return self.body is not None


def body_outcome(values: Sequence[float], body: Body, min_samples: int | None = None) -> BodyOutcome:
    """The honest body for ``values``: too few samples draw no body, a constant column draws a flat bar, anything
    else draws ``body``. Both deviations carry a reason so a caller can stamp it beside the figure."""
    floor = theme.min_interval_samples() if min_samples is None else min_samples
    if floor < 1:
        raise ValueError(f"min_samples {floor} is not at least 1")
    ordered = np.asarray(values, dtype=float)
    n = int(ordered.size)
    if n < floor:
        return BodyOutcome(None, reason=f"{n} sample(s) below statistics.min_interval_samples {floor}")
    finite = ordered[np.isfinite(ordered)]
    if finite.size != n:
        raise rules.FigureInputError(f"distribution holds {n - finite.size} non-finite value(s)")
    if float(np.ptp(finite)) == 0.0:
        return BodyOutcome(body, flat_bar=True, reason="constant column: a flat bar, not a KDE")
    return BodyOutcome(body)


def violin(
    ax: Axes,
    x: float,
    values: Sequence[float],
    width: float = 0.6,
    color: str = "",
    min_samples: int | None = None,
    points: int = 100,
) -> BodyOutcome:
    """A log-space Gaussian KDE of positive ``values``, clamped to the observed range, centred at ``x``.

    The KDE is evaluated only between the smallest and largest observation and renormalised there, so a violin
    never claims density outside the measured support. A constant column gets a flat bar; too few samples get
    no violin at all."""
    outcome = body_outcome(values, Body.VIOLIN, min_samples)
    if not outcome.drawn:
        return outcome
    ordered = np.asarray(values, dtype=float)
    chrome = theme.chrome()
    fill = color or chrome.muted
    if outcome.flat_bar:
        ax.hlines(float(ordered[0]), x - width / 2.0, x + width / 2.0, color=fill, linewidth=2.0)
        return outcome
    if not np.all(ordered > 0.0):
        raise rules.FigureInputError(f"a log violin needs positive values; got {ordered.tolist()}")
    from scipy.stats import gaussian_kde  # pyright: ignore[reportMissingTypeStubs]

    logs = np.log(ordered)
    grid = np.linspace(float(logs.min()), float(logs.max()), points)
    density = np.asarray(gaussian_kde(logs)(grid), dtype=float)
    total = float(np.trapezoid(density, grid))
    if not math.isfinite(total) or total <= 0.0:
        raise rules.FigureInputError("the log KDE has no density inside the observed range")
    half = width / 2.0 * density / density.max()
    ax.fill_betweenx(np.exp(grid), x - half, x + half, color=fill, alpha=0.6, linewidth=0.0)
    return outcome


def box_with_dots(
    ax: Axes,
    x: float,
    values: Sequence[float],
    width: float = 0.5,
    color: str = "",
    jitter: float = 0.08,
    min_samples: int | None = None,
) -> BodyOutcome:
    """A five-number box and the individual runs as dots beside it, so a reader sees both the summary and the data."""
    outcome = body_outcome(values, Body.BOX, min_samples)
    if not outcome.drawn:
        return outcome
    ordered = np.asarray(values, dtype=float)
    chrome = theme.chrome()
    edge = color or chrome.ink
    if outcome.flat_bar:
        ax.hlines(float(ordered[0]), x - width / 2.0, x + width / 2.0, color=edge, linewidth=2.0)
        return outcome
    artists = ax.boxplot(ordered, positions=[x], widths=width, showfliers=False, patch_artist=True)
    for box in artists["boxes"]:
        box.set(facecolor="none", edgecolor=edge)
    for part in ("whiskers", "caps", "medians"):
        for line in artists[part]:
            line.set(color=edge)
    positions = x + np.linspace(-jitter, jitter, ordered.size)
    ax.scatter(positions, ordered, s=8, color=chrome.muted, zorder=3)
    return outcome


def bar(
    ax: Axes,
    x: float,
    point: float,
    low: float | None = None,
    high: float | None = None,
    width_in: float = 0.12,
    color: str = "",
) -> object:
    """A bar from zero to ``point``, its width a physical ``width_in`` on the placed canvas (not a fraction of the
    axis), with an interval drawn on top when both ends are given."""
    if width_in <= 0.0:
        raise ValueError(f"bar width_in {width_in} is not positive")
    figure = ax.get_figure(root=True)
    if figure is None:
        raise ValueError("a bar needs an axes on a figure to measure its physical width")
    limits = ax.get_xlim()
    per_inch = (limits[1] - limits[0]) / (float(ax.get_position().width) * float(figure.get_size_inches()[0]))
    width = width_in * max(per_inch, 0.0)
    rectangle = ax.bar(x, point, width=width, color=color or theme.chrome().muted)[0]
    if (low is None) != (high is None):
        raise rules.FigureInputError("a bar interval needs both low and high, or neither")
    if low is not None and high is not None:
        interval_marker(ax, x, low, high, color=theme.chrome().ink)
    return rectangle


def interval_marker(
    ax: Axes, x: float, low: float, high: float, point: float | None = None, color: str = "", cap: float = 0.1
) -> object:
    """The CI of one mark: a segment between ``low`` and ``high`` with end caps, over an optional point."""
    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
        raise rules.FigureInputError(f"invalid interval {low!r}..{high!r} at x={x}")
    ink = color or theme.chrome().ink
    artist = ax.errorbar([x], [low + (high - low) / 2.0], yerr=[[(high - low) / 2.0]], fmt="none", ecolor=ink,
                         capsize=cap, color=ink)  # fmt: skip
    if point is not None:
        ax.scatter([x], [point], color=ink, s=12, zorder=3)
    return artist


def unity_line(ax: Axes, axis: str = "y") -> object:
    """The dashed 1x reference every speed-up axis needs (PLOTTING.md section 4)."""
    return _reference(ax, 1.0, axis)


def baseline_line(ax: Axes, value: float, axis: str = "y") -> object:
    """A dashed reference at an arbitrary ``value``."""
    if not math.isfinite(value):
        raise rules.FigureInputError(f"reference line value {value!r} is not finite")
    return _reference(ax, value, axis)


def _reference(ax: Axes, value: float, axis: str) -> object:
    style = {"color": theme.chrome().reference, "linestyle": "--", "linewidth": 0.8, "zorder": 0}
    match axis:
        case "y":
            return ax.axhline(value, **style)
        case "x":
            return ax.axvline(value, **style)
        case _:
            raise ValueError(f"reference axis {axis!r} is not x or y")


def grid(ax: Axes, which: str = "major", axis: str = "both") -> None:
    """Light major/minor ruling behind the data (PLOTTING.md section 5)."""
    chrome = theme.chrome()
    if which == "major":
        ax.grid(True, which="major", axis=axis, color=chrome.rule, linewidth=0.4, zorder=0)
    elif which == "minor":
        ax.grid(True, which="minor", axis=axis, color=chrome.minor_rule, linewidth=0.25, zorder=0)
    elif which == "both":
        grid(ax, "major", axis)
        grid(ax, "minor", axis)
    else:
        raise ValueError(f"grid which {which!r} is not major, minor or both")
