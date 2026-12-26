# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one rate row: efficacy's solved rate and kernel-runs' solved rate share this chrome, in percent units.

A caller hands fractions in ``[0, 1]``; the axis is drawn in ``[0, 100]`` so the same ticks and label serve both
figures. A fraction outside the unit interval is refused, not clipped.
"""

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.text import Annotation

from hpcagent_bench.stats import labels, rules, theme

__all__ = ["RATE_TICKS", "bounds_label", "rate_axis", "rate_label", "rate_marks"]

#: The shared ticks of a rate axis, in percent.
RATE_TICKS: tuple[float, ...] = (0.0, 25.0, 50.0, 75.0, 100.0)


def rate_label(fraction: float) -> str:
    """A fraction as a whole-percent label."""
    if not 0.0 <= fraction <= 1.0:
        raise rules.FigureInputError(f"rate {fraction!r} is outside [0, 1]")
    return f"{fraction * 100.0:.0f}%"


def bounds_label(low: float, high: float) -> str:
    """A rate known only to lie in ``[low, high]`` as a whole-percent label, one number when the two agree."""
    return rate_label(low) if low == high else f"{rate_label(low).removesuffix('%')}-{rate_label(high)}"


def rate_axis(ax: Axes, label: str = "Solved Rate", ticks: Sequence[float] = RATE_TICKS) -> None:
    """``ax`` in percent units with the shared ticks, grid and label."""
    if not ticks:
        raise ValueError("a rate axis needs at least one tick")
    ax.set_ylim(0.0, 100.0)
    ax.set_yticks(list(ticks))
    ax.set_ylabel(labels.title_case(label), color=theme.chrome().ink)
    ax.grid(True, axis="y", which="major", color=theme.chrome().rule, linewidth=0.4, zorder=0)


def rate_marks(ax: Axes, xs: Sequence[float], fractions: Sequence[float]) -> list[Annotation]:
    """Percent labels over one rate row, one per x, refusing a mismatched or out-of-range row."""
    if len(xs) != len(fractions):
        raise rules.FigureInputError(f"rate row has {len(fractions)} values for {len(xs)} positions")
    return [
        ax.annotate(
            rate_label(fraction), xy=(x, fraction * 100.0), xycoords=ax.transData,
            ha="center", va="bottom", annotation_clip=False,
        )
        for x, fraction in zip(xs, fractions, strict=True)
    ]  # fmt: skip
