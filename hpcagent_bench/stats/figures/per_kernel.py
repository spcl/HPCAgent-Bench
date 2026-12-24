# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-kernel figures (the one per-kernel drawing API): one column per kernel, one mark per series, one summary slot
per series. Callers build :class:`KernelCell` s into :class:`Series`, pick a :class:`Metric` per panel and call
:func:`figure_panels`; undelivered, pending and flagged cells are drawn but enter no summary."""

import dataclasses
import logging
import math
import pathlib
import textwrap
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import matplotlib.artist
import matplotlib.axes
import matplotlib.figure
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hpcagent_bench import study_tags
from hpcagent_bench.stats import distribution, population, population_answers, summary, theme
from hpcagent_bench.stats import style as plotstyle

__all__ = [
    "BOX_LINE_WIDTH",
    "BOX_STEP_SHARE",
    "BOX_WIDTH",
    "CHROME_PAD_IN",
    "CROSS_EDGE_WIDTH",
    "DODGE_SPAN",
    "FLAGGED_ANNOTATION",
    "FLAGGED_EDGE_WIDTH",
    "FLAGGED_MARKER",
    "FLAGGED_MARK_PT",
    "GRID_LINE_WIDTH",
    "INTERVAL_Z",
    "LEGEND_MARK_PT",
    "LOG",
    "MARK_GAP_RATIO",
    "MARK_PT",
    "MAX_SPEEDUP_TICKS",
    "MIN_EPISODES_FOR_SPREAD",
    "MIN_MARK_PT",
    "MIN_NAME_SCALE",
    "OPEN_LABELS",
    "OWED_LABEL",
    "OWED_SCALE",
    "PANEL_HEIGHT_IN",
    "PRINT_PANEL_HEIGHT_IN",
    "PROBE_BAND_IN",
    "REFERENCE_LINE_WIDTH",
    "RUN_BOX_ALPHA",
    "RUN_MARK_PT",
    "RUN_SPREAD",
    "STACK_GAP_IN",
    "SUMMARY_GAP",
    "SUMMARY_LINE_WIDTH",
    "SUMMARY_SLOT",
    "TOKEN_PAD_DECADES",
    "UNKNOWN_LABEL",
    "VALUE_PAD_OCTAVES",
    "KernelCell",
    "Metric",
    "Run",
    "Series",
    "SummaryReducer",
    "author_type",
    "bootstrap_point",
    "box_cells",
    "box_width",
    "cell_point",
    "column_pitch_in",
    "compact_tick_label",
    "dodge_offsets",
    "draw_box",
    "draw_ci",
    "draw_flagged",
    "draw_marks",
    "draw_runs",
    "draw_status",
    "draw_summary_column",
    "draw_summary_mark",
    "drawn_values",
    "exp2_or_nan",
    "figure_panels",
    "fit_canvas",
    "fit_ylabels",
    "grid_125",
    "kernel_cells",
    "kernel_interval",
    "kernel_medians",
    "kernel_tick_label",
    "label_kernel_ticks",
    "mark_size",
    "min_text_pt",
    "octave_ticks",
    "run_cells",
    "run_count_label",
    "save",
    "size_defaults",
    "speedup_series_metric",
    "speedup_yticks",
    "split_in_two",
    "status_handles",
    "style_panel",
    "style_speedup_axis",
    "style_token_axis",
    "style_value_axis",
    "summary_centre_x",
    "summary_geomean",
    "summary_separator_x",
    "summary_slot_x",
    "token_limits",
    "token_series_metric",
    "usable",
]

LOG = logging.getLogger(__name__)


#: Episodes per kernel at or above which ``box`` draws an actual box instead of a point.
MIN_EPISODES_FOR_SPREAD: int = 3

#: A single panel's height, inches, for a figure authored at double-column width.
PANEL_HEIGHT_IN: float = 1.8
#: A single panel's height at print size (``width_in`` given): a text-width strip of forty kernels.
PRINT_PANEL_HEIGHT_IN: float = 1.12


def author_type() -> plotstyle.TypeScale:
    """Authoring scale: type cut to about half, kernel names and key at half tick size, print weights."""
    author = plotstyle.type_scale("author")
    return dataclasses.replace(
        author,
        tick_pt=author.tick_pt * 0.55,
        label_pt=author.label_pt * 0.72,
        legend_pt=author.tick_pt * 0.5,
        annotation_pt=author.tick_pt * 0.5,
        line_width=plotstyle.type_scale("print").line_width,
    )


#: How far the kernel names may shrink below their starting ``annotation_pt`` to fit the column pitch.
MIN_NAME_SCALE: float = 0.6


def min_text_pt(type_: plotstyle.TypeScale, size: float) -> float:
    """The smallest a fitted text of ``size`` may get: the shared print floor at print size,
    :data:`MIN_NAME_SCALE` of it at authoring size."""
    return theme.tier("print").min_pt if type_ == plotstyle.type_scale("print") else size * MIN_NAME_SCALE


#: Line weights in points beside the scale's own ``line_width``.
REFERENCE_LINE_WIDTH: float = 0.9
GRID_LINE_WIDTH: float = 0.7
BOX_LINE_WIDTH: float = 0.6
SUMMARY_LINE_WIDTH: float = 1.3
CROSS_EDGE_WIDTH: float = 1.2
FLAGGED_EDGE_WIDTH: float = 1.4

#: Air between the canvas edge and the chrome :func:`fit_canvas` measures, in inches.
CHROME_PAD_IN: float = 0.04


class Run(NamedTuple):
    """One run of a designed repeat (:func:`population_answers.designed_runs`): its number, its value (S_i when
    solved, :data:`population.NOT_DELIVERED` otherwise) and its state."""

    number: int
    value: float
    state: population_answers.RunState


@dataclasses.dataclass(frozen=True, slots=True)
class KernelCell:
    """One kernel's values for one series, sorted, and the status that decides its mark."""

    kernel: str
    episodes: tuple[float, ...]
    #: False: served but never verified. Still scores 1x, still spends tokens, enters no summary.
    delivered: bool = True
    #: Disowned by the judge or an audit: the value is drawn but not believed (:func:`draw_flagged`).
    flagged: bool = False
    #: A (low, high) the caller already has for this kernel. ``None`` lets ``ci`` bootstrap one.
    interval: tuple[float, float] | None = None
    #: Served but not attempted yet: drawn as a "?" at 1x. Also undelivered, so no summary either.
    pending: bool = False
    #: Every run of a designed repeat, in run order; ``episodes`` then holds the GRADED runs' values.
    runs: tuple[Run, ...] = ()
    #: Timed-run bootstrap replicates of the cell's speedup (:func:`summary.rep_replicates`); empty = none kept.
    replicates: tuple[float, ...] = ()

    @property
    def n(self) -> int:
        """The number of episodes."""
        return len(self.episodes)

    def median(self) -> float:
        """The median episode value, or NaN if there is none."""
        return float(np.median(self.episodes)) if self.episodes else math.nan


def usable(value: float) -> bool:
    """Whether ``value`` is a finite positive number, the only kind a log axis can place."""
    return math.isfinite(value) and value > 0.0


def kernel_interval(low: float, high: float) -> tuple[float, float] | None:
    """``(low, high)`` when both ends are usable and ``low < high``, else no interval."""
    return (low, high) if usable(low) and usable(high) and low < high else None


def kernel_cells(
    values: Mapping[str, float],
    kernels: Sequence[str],
    fill: bool = True,
    delivered: Mapping[str, bool] | None = None,
    low: Mapping[str, float] | None = None,
    high: Mapping[str, float] | None = None,
    pending: frozenset[str] = frozenset(),
    replicates: Mapping[str, tuple[float, ...]] | None = None,
) -> tuple[KernelCell, ...]:
    """One single-value cell per kernel of ``kernels`` from a ``kernel -> value`` map: a missing value is an
    undelivered :data:`~hpcagent_bench.stats.population.NOT_DELIVERED` cell under ``fill`` (else left out);
    ``low``/``high`` give an interval where ``low < high``; ``pending`` kernels are pending cells; ``replicates``
    carry each kernel's timed-run speedup draws into the summary."""
    delivered = delivered or {}
    low, high = low or {}, high or {}
    replicates = replicates or {}
    cells: list[KernelCell] = []
    for kernel in kernels:
        value = values.get(kernel, math.nan)
        if kernel in pending:
            cells.append(KernelCell(kernel, (population.NOT_DELIVERED,), delivered=False, pending=True))
        elif usable(value):
            interval = kernel_interval(low.get(kernel, math.nan), high.get(kernel, math.nan))
            cells.append(
                KernelCell(
                    kernel, (float(value),), delivered.get(kernel, True), interval=interval,
                    replicates=replicates.get(kernel, ()),
                )
            )  # fmt: skip
        elif fill:
            cells.append(KernelCell(kernel, (population.NOT_DELIVERED,), delivered=False))
    return tuple(cells)


def exp2_or_nan(value: float) -> float:
    """``2**value``, or NaN through NaN/inf -- for mapping a log2-space bootstrap end back to a ratio."""
    return 2.0**value if math.isfinite(value) else math.nan


def bootstrap_point(cell: KernelCell, log2_space: bool) -> tuple[float, float, float]:
    """``(median, low, high)`` for the ``ci`` style: bootstrap median CI, in log2 space for a ratio
    (so the interval is symmetric about the geometric centre) and in linear space for a count."""
    values = np.asarray(cell.episodes, dtype=np.float64)
    space = np.log2(values) if log2_space else values
    med, low, high, _ = summary.median_ci(space, drop=False, warn=False, min_n=summary.MIN_INTERVAL_SAMPLES)
    if not log2_space:
        return med, low, high
    return exp2_or_nan(med), exp2_or_nan(low), exp2_or_nan(high)


def cell_point(cell: KernelCell, log2_space: bool) -> tuple[float, float, float]:
    """``(point, low, high)`` a measured cell draws: its own interval around its median when the
    caller gave one, else the bootstrap median CI over its episodes (:func:`bootstrap_point`)."""
    if cell.interval is not None:
        return cell.median(), *cell.interval
    return bootstrap_point(cell, log2_space)


def kernel_medians(cells: Sequence[KernelCell]) -> np.ndarray:
    """The plotted kernels' own per-kernel medians over the solved kernels only: undelivered,
    pending and flagged cells are drawn but never enter a summary."""
    return np.array(
        [cell.median() for cell in cells if cell.delivered and not cell.flagged and math.isfinite(cell.median())],
        dtype=np.float64,
    )


def summary_geomean(cells: Sequence[KernelCell]) -> tuple[float, float, float]:
    """``(geomean, low, high)`` over the plotted kernels' own medians, with its 95% bootstrap interval, withheld below
    :data:`~hpcagent_bench.stats.summary.MIN_INTERVAL_SAMPLES` kernels: nested over the kernels and their timed
    runs when any kernel kept its runs (:func:`~hpcagent_bench.stats.summary.nested_geomean_interval`), else BCa over
    the kernels (:func:`~hpcagent_bench.stats.summary.geomean_interval`)."""
    summarized = [cell for cell in cells if cell.delivered and not cell.flagged and math.isfinite(cell.median())]
    points = kernel_medians(cells)
    if any(cell.replicates for cell in summarized):
        drawn = [np.asarray(cell.replicates if cell.n == 1 else (), dtype=np.float64) for cell in summarized]
        interval = summary.nested_geomean_interval(points, drawn)
    else:
        interval = summary.geomean_interval(points)
    return interval.point, interval.low, interval.high


#: A metric's summary reducer: the plotted kernels' cells in, ``(point, low, high)`` out.
SummaryReducer = Callable[[Sequence["KernelCell"]], tuple[float, float, float]]


def drawn_values(cells: Sequence[KernelCell]) -> list[float]:
    """Every usable value ``cells`` draw a mark at, never an interval end (a wide interval would flatten the
    axis)."""
    return [v for cell in cells for v in cell.episodes if usable(v)]


#: The most labelled powers of two a speedup axis carries; a wider range labels every second (or
#: third) octave instead.
MAX_SPEEDUP_TICKS: int = 7

#: Octaves of air past the outermost speedup ticks, so a mark sitting on one is never cut by the frame.
VALUE_PAD_OCTAVES: float = 0.35


def speedup_yticks(cells: Sequence[KernelCell], max_ticks: int = MAX_SPEEDUP_TICKS) -> list[float]:
    """Powers of two spanning every plotted value, always at least ``1/4x .. 4x`` and always 1x, in
    steps of as many octaves as keep the count at or under ``max_ticks``."""
    values = drawn_values(cells)
    return octave_ticks(min(values, default=1.0), max(values, default=1.0), max_ticks)


def octave_ticks(low: float, high: float, max_ticks: int = MAX_SPEEDUP_TICKS) -> list[float]:
    """:func:`speedup_yticks` over the ratios ``low`` to ``high``."""
    low_exp = min(-2, math.floor(math.log2(low)))
    high_exp = max(2, math.ceil(math.log2(high)))
    step = 1
    while True:
        first, last = math.floor(low_exp / step) * step, math.ceil(high_exp / step) * step
        if (last - first) // step + 1 <= max_ticks:
            return [2.0**exp for exp in range(first, last + 1, step)]
        step += 1


#: Decades of air past the smallest and the largest plotted token value.
TOKEN_PAD_DECADES: float = 0.08


def grid_125(low: float, high: float) -> list[float]:
    """The 1-2-5 values in ``[low, high]``: where :func:`plotstyle.value_axis` puts a log10 axis's
    labelled majors."""
    decades = range(math.floor(math.log10(low)) - 1, math.ceil(math.log10(high)) + 2)
    return [m * 10.0**k for k in decades for m in (1.0, 2.0, 5.0) if low <= m * 10.0**k <= high]


def token_limits(cells: Sequence[KernelCell]) -> tuple[float, float]:
    """Every plotted token value with a little air, widened to the next 1-2-5 values outward when
    that window would label fewer than two ticks."""
    values = drawn_values(cells)
    if not values:
        return 1.0, 10.0
    pad = 10.0**TOKEN_PAD_DECADES
    low, high = min(values) / pad, max(values) * pad
    if len(grid_125(low, high)) >= 2:
        return low, high
    return max(grid_125(low / 10.0, low)), min(grid_125(high, high * 10.0))


def style_speedup_axis(
    ax: matplotlib.axes.Axes,
    cells: Sequence[KernelCell],
    tick_pt: float | None = None,
    reference_color: str = plotstyle.REFERENCE,
) -> None:
    """Powers of two, read back as ratios, over limits pinned just past them, with a major grid and
    the shared minor ruling on the value axis and nothing on the kernel axis."""
    tick_pt = author_type().tick_pt if tick_pt is None else tick_pt
    ax.set_yscale("log", base=2)
    ticks = speedup_yticks(cells)
    ax.set_yticks(ticks)
    ax.set_yticklabels([plotstyle.ratio_tick_label(tick) for tick in ticks], fontsize=tick_pt)
    plotstyle.minor_ticks(ax.yaxis, plotstyle.MinorKind.RATIO)
    pad = 2.0**VALUE_PAD_OCTAVES
    ax.set_ylim(ticks[0] / pad, ticks[-1] * pad)
    ax.axhline(1.0, color=reference_color, linewidth=REFERENCE_LINE_WIDTH, zorder=1)
    ax.grid(axis="y", which="major", color=plotstyle.RULE, linewidth=GRID_LINE_WIDTH, zorder=0)
    ax.set_axisbelow(True)


def style_token_axis(ax: matplotlib.axes.Axes, cells: Sequence[KernelCell], tick_pt: float | None = None) -> None:
    """A log10 value axis over the plotted values (:func:`token_limits`), majors at 1-2-5."""
    tick_pt = author_type().tick_pt if tick_pt is None else tick_pt
    ax.set_yscale("log")
    ax.set_ylim(*token_limits(cells))
    plotstyle.value_axis(ax, "y", log_base=plotstyle.LOG_BASE)
    ax.tick_params(axis="y", labelsize=tick_pt)


@dataclasses.dataclass(frozen=True, slots=True)
class Series:
    """One drawn population inside a panel (a model, a language, a device, a condition, a column), with its own
    colour; an empty series still holds its dodge offset and summary slot."""

    label: str
    cells: tuple[KernelCell, ...]
    color: str
    marker: study_tags.Marker = "o"
    filled: bool = True


#: Total x width one kernel column's series are spread over by default.
DODGE_SPAN: float = 0.62


def dodge_offsets(count: int, span: float = DODGE_SPAN) -> list[float]:
    """Evenly spaced x offsets for ``count`` series sharing one kernel column, centred on it, the
    outermost two ``span`` apart (0 stacks every series on the column)."""
    if count < 2:
        return [0.0] * count
    step = span / (count - 1)
    return [-span / 2.0 + i * step for i in range(count)]


#: A mark's diameter in points where it has room, the smallest a crowded column may shrink it to,
#: and how much of the gap to its neighbour a mark may cover.
MARK_PT: float = 4.5
MIN_MARK_PT: float = 2.6
MARK_GAP_RATIO: float = 1.7


def mark_size(pitch_in: float, n_series: int, span: float = DODGE_SPAN) -> float:
    """A mark's area in points squared: :data:`MARK_PT` across where the marks have room, shrinking
    with the gap to the nearest neighbour down to :data:`MIN_MARK_PT` where they do not."""
    dodged = n_series > 1 and span > 0.0
    gap_pt = plotstyle.POINTS_PER_INCH * pitch_in * (span / (n_series - 1) if dodged else 1.0)
    return max(MIN_MARK_PT, min(MARK_PT, MARK_GAP_RATIO * gap_pt)) ** 2


def column_pitch_in(ax: matplotlib.axes.Axes) -> float:
    """Inches of ``ax``'s kernel axis per column, as it is laid out now."""
    low, high = ax.get_xlim()
    return float(ax.bbox.width) / ax.figure.dpi / (high - low)


#: Drawn under the marks' white halos (:data:`~hpcagent_bench.stats.style.FILL_Z`), never over them.
INTERVAL_Z: float = 2.0

#: The mark for a disowned answer, the superscript that separates it from an unanswered one, and the
#: mark's size in points.
FLAGGED_MARKER: str = "X"
FLAGGED_ANNOTATION: str = "*"
FLAGGED_MARK_PT: float = 5.0


def draw_flagged(
    ax: matplotlib.axes.Axes, x: float, value: float, color: str, annotation_pt: float | None = None
) -> None:
    """A disowned answer at the value it claimed: a filled cross carrying a ``*`` so it is never
    read as an unanswered kernel's plain cross."""
    annotation_pt = author_type().annotation_pt if annotation_pt is None else annotation_pt
    ax.plot(
        [x], [value], marker=FLAGGED_MARKER, markersize=FLAGGED_MARK_PT, markeredgewidth=FLAGGED_EDGE_WIDTH,
        color=color, linestyle="none", zorder=4,
    )  # fmt: skip
    ax.annotate(
        FLAGGED_ANNOTATION, (x, value), textcoords="offset points", xytext=(3.5, 2.0), color=color,
        fontsize=annotation_pt, ha="left", va="bottom", zorder=4, annotation_clip=False,
    )  # fmt: skip


def draw_status(
    ax: matplotlib.axes.Axes, cell: KernelCell, x: float, one: Series, size: float, type_: plotstyle.TypeScale
) -> bool:
    """Draw ``cell`` as the mark its status calls for (pending, undelivered, flagged) and say so; a
    measured cell is left to the caller's style."""
    if cell.pending:
        plotstyle.pending_mark(ax, x, population.NOT_DELIVERED, one.color, size=size)
    elif not cell.delivered:
        plotstyle.point_mark(ax, x, cell.median(), one.color, one.marker, filled=False, size=size, delivered=False)
    elif cell.flagged:
        draw_flagged(ax, x, cell.median(), one.color, type_.annotation_pt)
    else:
        return False
    return True


def draw_ci(
    ax: matplotlib.axes.Axes,
    one: Series,
    x_of: Mapping[str, int],
    log2_space: bool,
    offset: float = 0.0,
    size: float = MARK_PT**2,
    type_: plotstyle.TypeScale | None = None,
) -> None:
    """``one``'s cells over the kernels of ``x_of``: each measured cell a point with its interval
    (:func:`cell_point`), each other cell the mark its status calls for (:func:`draw_status`)."""
    type_ = author_type() if type_ is None else type_
    for cell in one.cells:
        if cell.kernel not in x_of:
            continue
        x = x_of[cell.kernel] + offset
        if draw_status(ax, cell, x, one, size, type_):
            continue
        point, low, high = cell_point(cell, log2_space)
        if math.isfinite(low) and math.isfinite(high) and low < high:
            ax.vlines(x, low, high, color=one.color, linewidth=type_.line_width, alpha=0.6, zorder=INTERVAL_Z)
        elif cell.n > 1:
            # Too few episodes for an interval (summary.MIN_INTERVAL_SAMPLES): each one is drawn instead.
            for value, dx in zip(cell.episodes, dodge_offsets(cell.n, RUN_SPREAD * BOX_WIDTH), strict=True):
                plotstyle.point_mark(ax, x + dx, value, one.color, "o", True, size=RUN_MARK_PT**2)
        plotstyle.point_mark(ax, x, point, one.color, one.marker, one.filled, size=size)


#: A lone series' box width, in kernel columns.
BOX_WIDTH: float = 0.5
#: How much of a series' dodge step its box takes when several share a column.
BOX_STEP_SHARE: float = 0.8
#: A box's fill opacity, and the lighter one under a cell's run dots so the dots read on top of it.
BOX_ALPHA: float = 0.55
RUN_BOX_ALPHA: float = 0.22
#: A run dot's diameter in points, and the share of its box width the runs are spread over.
RUN_MARK_PT: float = 2.4
RUN_SPREAD: float = 0.8
#: An owed run's "?" area against a run dot's: a glyph inks less of its box than a disc.
OWED_SCALE: float = 2.5

OWED_LABEL: str = "Owed a Final Grade or a Rerun (Drawn at 1x)"
UNKNOWN_LABEL: str = "Outcome Unknown (Drawn at 1x)"

#: The run states without an outcome, each a "?" at 1x and out of every count and box, with its key entry.
OPEN_LABELS: dict[population_answers.RunState, str] = {
    population_answers.RunState.OWED: OWED_LABEL,
    population_answers.RunState.UNKNOWN: UNKNOWN_LABEL,
}


def box_width(n_series: int, span: float = DODGE_SPAN) -> float:
    """One series' box width: :data:`BOX_WIDTH` alone, else :data:`BOX_STEP_SHARE` of the dodge step."""
    if n_series < 2 or span <= 0.0:
        return BOX_WIDTH
    return min(BOX_WIDTH, BOX_STEP_SHARE * span / (n_series - 1))


def draw_box(
    ax: matplotlib.axes.Axes,
    one: Series,
    x_of: Mapping[str, int],
    size: float = MARK_PT**2,
    type_: plotstyle.TypeScale | None = None,
    offset: float = 0.0,
    width: float = BOX_WIDTH,
) -> None:
    """A real box for a kernel with :data:`MIN_EPISODES_FOR_SPREAD`+ episodes, a point otherwise, at
    ``offset`` from its column; a cell with runs also gets every run on top (:func:`draw_runs`)."""
    type_ = author_type() if type_ is None else type_
    boxed: list[KernelCell] = []
    for cell in one.cells:
        if cell.kernel not in x_of:
            continue
        x = x_of[cell.kernel] + offset
        if cell.runs:
            draw_runs(ax, cell, x, one.color, width, type_)
        elif draw_status(ax, cell, x, one, size, type_):
            continue
        if cell.n >= MIN_EPISODES_FOR_SPREAD:
            boxed.append(cell)
        elif cell.n and not cell.runs:
            plotstyle.point_mark(ax, x, cell.median(), one.color, one.marker, one.filled, size=size)
    if boxed:
        alpha = RUN_BOX_ALPHA if any(cell.runs for cell in boxed) else BOX_ALPHA
        box_cells(ax, boxed, [x_of[cell.kernel] + offset for cell in boxed], one.color, type_, width, alpha)


def box_cells(
    ax: matplotlib.axes.Axes,
    cells: Sequence[KernelCell],
    positions: Sequence[float],
    color: str,
    type_: plotstyle.TypeScale,
    width: float = BOX_WIDTH,
    alpha: float = BOX_ALPHA,
    whis: float | tuple[float, float] = 1.5,
) -> None:
    """One box per cell over its episodes at ``positions``, filled and outlined in ``color``; whiskers to
    ``whis`` (matplotlib's: a multiple of the IQR, or a (low, high) percentile pair). No cells draw nothing
    (matplotlib reads an empty list as one dataset)."""
    if not cells:
        return
    artists = ax.boxplot(
        [list(cell.episodes) for cell in cells],
        positions=list(positions),
        widths=width,
        whis=whis,
        patch_artist=True,
        manage_ticks=False,
        showfliers=False,
        medianprops={"color": "0.1", "linewidth": type_.line_width},
    )
    for box in artists["boxes"]:
        box.set(facecolor=color, edgecolor=color, alpha=alpha, linewidth=BOX_LINE_WIDTH)
    for line in [*artists["whiskers"], *artists["caps"]]:
        line.set(color=color, linewidth=BOX_LINE_WIDTH)


def run_count_label(runs: Sequence[Run]) -> str:
    """``solved/graded``, then ``+N?`` for the runs without an outcome (:data:`OPEN_LABELS`)."""
    solved = sum(run.state == population_answers.RunState.SOLVED for run in runs)
    unsettled = sum(run.state in OPEN_LABELS for run in runs)
    label = f"{solved}/{len(runs) - unsettled}"
    return f"{label} +{unsettled}?" if unsettled else label


def draw_runs(
    ax: matplotlib.axes.Axes, cell: KernelCell, x: float, color: str, width: float, type_: plotstyle.TypeScale
) -> None:
    """Every run of ``cell`` as a small dot spread across its box in run order -- solved filled at its
    value, unsolved hollow and crossed at 1x, owed or unknown a "?" at 1x -- and :func:`run_count_label` above."""
    size = RUN_MARK_PT**2
    for run, dx in zip(cell.runs, dodge_offsets(len(cell.runs), RUN_SPREAD * width), strict=True):
        if run.state in OPEN_LABELS:
            plotstyle.pending_mark(ax, x + dx, population.NOT_DELIVERED, plotstyle.MUTED, size=OWED_SCALE * size)
        else:
            solved = run.state == population_answers.RunState.SOLVED
            plotstyle.point_mark(ax, x + dx, run.value, color, "o", True, size=size, delivered=solved)
    top = max(run.value for run in cell.runs if usable(run.value))
    ax.annotate(
        run_count_label(cell.runs), xy=(x, top), xytext=(0, 3), textcoords="offset points", ha="center",
        va="bottom", fontsize=type_.annotation_pt, color=color, gid=plotstyle.CLEAR_GID, annotation_clip=False,
    )  # fmt: skip


#: Gap (in x-axis units) between the last kernel column and the dashed separator, and between the
#: separator and the summary column.
SUMMARY_GAP: float = 0.7

#: X distance between consecutive series' summary marks, in kernel columns.
SUMMARY_SLOT: float = 1.0


def summary_separator_x(n_kernels: int) -> float:
    """The x position of the dashed separator between the kernels and the summary slots."""
    return n_kernels - 0.5 + SUMMARY_GAP


def summary_slot_x(n_kernels: int, slot: int) -> float:
    """The x position of the ``slot``-th series' summary mark, past the dashed separator."""
    return summary_separator_x(n_kernels) + SUMMARY_GAP + slot * SUMMARY_SLOT


def summary_centre_x(n_kernels: int, slots: int) -> float:
    """The x position centred under the summary column's ``slots`` slots."""
    return (summary_slot_x(n_kernels, 0) + summary_slot_x(n_kernels, max(slots, 1) - 1)) / 2.0


def draw_summary_column(
    ax: matplotlib.axes.Axes,
    n_kernels: int,
    slots: int,
    label: str,
    type_: plotstyle.TypeScale,
    annotate: bool = True,
) -> None:
    """The dashed separator and a label above the column's slots naming its statistic, as an annotation (a shared
    stacked x axis would move a per-panel tick label); :func:`style_panel` uses a shared tick when all agree."""
    ax.axvline(
        summary_separator_x(n_kernels),
        color=plotstyle.RULE,
        linestyle=(0, (3, 3)),
        linewidth=type_.line_width,
        zorder=1,
    )
    if not annotate:
        return
    centre = summary_centre_x(n_kernels, slots)
    ax.annotate(
        label, xy=(centre, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points",
        ha="center", va="bottom", fontsize=type_.annotation_pt, color=plotstyle.MUTED, annotation_clip=False,
    )  # fmt: skip


def draw_summary_mark(
    ax: matplotlib.axes.Axes,
    cells: Sequence[KernelCell],
    x: float,
    one: Series,
    metric: "Metric",
    type_: plotstyle.TypeScale,
    size: float,
    value: bool = True,
) -> None:
    """One series' summary: the reducer's point with its interval and, when ``value``, its value printed above
    (settled clear at save time)."""
    point, low, high = metric.summary_reducer(cells)
    if not math.isfinite(point):
        return
    if math.isfinite(low) and math.isfinite(high) and low < high:
        ax.vlines(x, low, high, color=one.color, linewidth=SUMMARY_LINE_WIDTH, alpha=0.7, zorder=INTERVAL_Z)
    plotstyle.point_mark(ax, x, point, one.color, one.marker, one.filled, size=size)
    if not value:
        return
    ax.annotate(
        metric.value_label(point), xy=(x, high if math.isfinite(high) else point), xytext=(0, 2),
        textcoords="offset points", rotation=90, ha="center", va="bottom", fontsize=type_.annotation_pt,
        color=one.color, gid=plotstyle.CLEAR_GID, annotation_clip=False,
    )  # fmt: skip


def kernel_tick_label(kernel: str) -> str:
    """The kernel's short manifest name (:func:`study_tags.kernel_short_display_name`), folded
    at the short-name limit onto as many lines as it needs, never cut."""
    name = study_tags.kernel_short_display_name(kernel)
    return "\n".join(textwrap.wrap(name, study_tags.SHORT_NAME_MAX, break_long_words=False))


def compact_tick_label(kernel: str) -> str:
    """:func:`kernel_tick_label` at print size: the compact name
    (:func:`study_tags.kernel_compact_display_name`), folded like it, never cut."""
    name = study_tags.kernel_compact_display_name(kernel)
    return "\n".join(textwrap.wrap(name, study_tags.COMPACT_NAME_MAX, break_long_words=False))


@dataclasses.dataclass(frozen=True, slots=True)
class Metric:
    """One panel's identity: its series, axis kind, label and summary reducer -- everything
    :func:`style_panel` and :func:`draw_marks` need besides the shared kernel order."""

    series: tuple[Series, ...]
    log2_space: bool
    ylabel: str
    summary_reducer: SummaryReducer
    summary_label: str
    #: How a summary point's own value is printed beside it.
    value_label: Callable[[float], str] = plotstyle.ratio_label
    #: The 1x line's colour on a ratio axis: neutral, or a named baseline's own colour.
    reference_color: str = plotstyle.REFERENCE

    @property
    def cells(self) -> tuple[KernelCell, ...]:
        """Every series' cells, for the callers that only need the kernel axis."""
        return tuple(cell for one in self.series for cell in one.cells)


def speedup_series_metric(series: Sequence[Series], ylabel: str, reference_color: str = plotstyle.REFERENCE) -> Metric:
    """A ratio panel: log2 axis, geomean summary, values printed as ratios."""
    return Metric(tuple(series), True, ylabel, summary_geomean, "Geomean", reference_color=reference_color)


def token_series_metric(series: Sequence[Series], ylabel: str) -> Metric:
    """A count panel: log10 axis, geomean summary, values printed with a magnitude suffix."""
    return Metric(tuple(series), False, ylabel, summary_geomean, "Geomean", plotstyle.decade_label)


def style_panel(
    ax: matplotlib.axes.Axes,
    metric: Metric,
    kernels: Sequence[str],
    summary_column: bool,
    label_ticks: bool,
    type_: plotstyle.TypeScale | None = None,
    slots: int = 0,
    tick_label: Callable[[str], str] = kernel_tick_label,
    summary_tick: bool = False,
) -> None:
    """Every piece of ``ax``'s chrome and none of its data, sized from the cells, drawn before any mark so
    :func:`fit_canvas` can measure it. ``slots`` reserves summary slots; ``summary_tick`` names the summary column
    with a shared x tick (only when every panel reports the same statistic)."""
    type_ = author_type() if type_ is None else type_
    n = len(kernels)
    slots = slots or len(metric.series)
    ax.set_xlim(-0.6, summary_slot_x(n, slots - 1) + 0.6 if summary_column else n - 0.4)
    # A shared stacked x axis hands one panel's tick labels to all of them, so the summary tick is
    # only drawn when every panel's statistic is the same (see draw_summary_column).
    named_summary = summary_column and summary_tick
    ax.set_xticks([*range(n), summary_centre_x(n, slots)] if named_summary else list(range(n)))
    if label_ticks:
        names = [tick_label(kernel) for kernel in kernels]
        label_kernel_ticks(ax, names, metric.summary_label if named_summary else "", type_)
    else:
        ax.set_xticklabels([])
    if summary_column:
        draw_summary_column(ax, n, slots, metric.summary_label, type_, annotate=not named_summary)
    style_value_axis(ax, metric, kernels, type_)
    plotstyle.despine(ax)


def label_kernel_ticks(
    ax: matplotlib.axes.Axes, names: Sequence[str], summary: str, type_: plotstyle.TypeScale
) -> None:
    """The kernel ticks' ``names``, rotated, then -- when given -- ``summary`` horizontal under its column."""
    ax.set_xticklabels(
        [*names, summary] if summary else list(names), rotation=90, fontsize=type_.annotation_pt, linespacing=0.95
    )
    if summary:
        ax.get_xticklabels()[-1].set_rotation(0)


def style_value_axis(
    ax: matplotlib.axes.Axes, metric: Metric, kernels: Sequence[str], type_: plotstyle.TypeScale
) -> None:
    """``metric``'s value axis, limits from its cells over ``kernels``, and its label."""
    named = set(kernels)
    cells = [cell for cell in metric.cells if cell.kernel in named]
    if metric.log2_space:
        style_speedup_axis(ax, cells, type_.tick_pt, metric.reference_color)
    else:
        style_token_axis(ax, cells, type_.tick_pt)
    ax.set_ylabel(metric.ylabel, fontsize=type_.label_pt)


def draw_marks(
    ax: matplotlib.axes.Axes,
    metric: Metric,
    kernels: Sequence[str],
    body: distribution.Body,
    summary_column: bool,
    size: float,
    span: float = DODGE_SPAN,
    type_: plotstyle.TypeScale | None = None,
    summary_values: bool = True,
) -> None:
    """Every series' cells over ``kernels``, spread by :func:`dodge_offsets`, plus each series'
    summary in its own slot, sized no smaller than the kernel marks."""
    type_ = author_type() if type_ is None else type_
    x_of = {kernel: i for i, kernel in enumerate(kernels)}
    width = box_width(len(metric.series), span)
    for one, offset in zip(metric.series, dodge_offsets(len(metric.series), span), strict=True):
        if body is distribution.Body.BOX:
            draw_box(ax, one, x_of, size, type_, offset, width)
        else:
            draw_ci(ax, one, x_of, metric.log2_space, offset, size, type_)
    if not summary_column:
        return
    summary_size = max(size, mark_size(column_pitch_in(ax), 1))
    for slot, one in enumerate(metric.series):
        cells = [cell for cell in one.cells if cell.kernel in x_of]
        x = summary_slot_x(len(kernels), slot)
        draw_summary_mark(ax, cells, x, one, metric, type_, summary_size, summary_values)


#: Marker size of a key entry, in points: sized to the key's own text, not to a figure's marks.
LEGEND_MARK_PT: float = 5.0


def status_handles(metrics: Sequence[Metric]) -> list[matplotlib.artist.Artist]:
    """The key entries for the status marks ``metrics`` actually draw: the undelivered cross, the
    pending "?" and the owed or unknown run's "?", each only when some cell (or run) draws one."""
    cells = [cell for metric in metrics for cell in metric.cells]
    states = {run.state for cell in cells for run in cell.runs}
    handles: list[matplotlib.artist.Artist] = []
    if any(not cell.delivered and not cell.pending for cell in cells) or population_answers.RunState.UNSOLVED in states:
        handles.append(
            matplotlib.lines.Line2D(
                [],
                [],
                marker="x",
                linestyle="none",
                color=plotstyle.MUTED,
                markeredgewidth=CROSS_EDGE_WIDTH,
                markersize=LEGEND_MARK_PT,
                label=plotstyle.NOT_DELIVERED_LABEL,
            )
        )
    if any(cell.pending for cell in cells):
        handles.append(plotstyle.pending_legend_mark(LEGEND_MARK_PT))
    for state, label in OPEN_LABELS.items():
        if state in states:
            unsettled = plotstyle.pending_legend_mark(LEGEND_MARK_PT)
            unsettled.set_label(label)
            handles.append(unsettled)
    return handles


def figure_panels(
    metrics: Sequence[Metric],
    kernels: Sequence[str],
    body: distribution.Body,
    summary_column: bool,
    title: str,
    width_in: float | None = None,
    legend: Sequence[matplotlib.artist.Artist] = (),
    pitch_in: float | None = None,
    span: float = DODGE_SPAN,
    panel_height_in: float | None = None,
    tick_label: Callable[[str], str] | None = None,
    summary_values: bool = True,
) -> matplotlib.figure.Figure:
    """``metrics`` as panels stacked on one kernel axis, names under the last; ``width_in`` draws at print size,
    else double-column authoring width (or ``pitch_in`` per column). Every panel reserves the same summary slots."""
    plotstyle.apply()
    type_, width, panel_height_in, tick_label = size_defaults(width_in, panel_height_in, tick_label)
    fig, grid = plt.subplots(
        len(metrics), 1, sharex=True, figsize=(width, len(metrics) * panel_height_in), squeeze=False
    )
    fig.set_dpi(theme.dpi())  # measure at the dpi save() writes
    axes = [row[0] for row in grid]
    slots = max(len(metric.series) for metric in metrics)
    summary_tick = len({metric.summary_label for metric in metrics}) == 1
    for index, (ax, metric) in enumerate(zip(axes, metrics, strict=True)):
        style_panel(ax, metric, kernels, summary_column, index == len(axes) - 1, type_, slots, tick_label, summary_tick)
    fit_canvas(fig, axes, title, legend, type_, panel_height_in, pitch_in)
    size = mark_size(column_pitch_in(axes[0]), slots, span)
    for ax, metric in zip(axes, metrics, strict=True):
        draw_marks(ax, metric, kernels, body, summary_column, size, span, type_, summary_values)
    return fig


def size_defaults(
    width_in: float | None, panel_height_in: float | None, tick_label: Callable[[str], str] | None
) -> tuple[plotstyle.TypeScale, float, float, Callable[[str], str]]:
    """``(type scale, width, panel height, tick label)``: print size when ``width_in`` is given,
    authored size otherwise, each overridden by the caller's own ``panel_height_in``/``tick_label``."""
    if width_in is None:
        return (
            author_type(),
            theme.double_column_width(),
            panel_height_in or PANEL_HEIGHT_IN,
            tick_label or kernel_tick_label,
        )
    return (
        plotstyle.type_scale("print"),
        width_in,
        panel_height_in or PRINT_PANEL_HEIGHT_IN,
        tick_label or compact_tick_label,
    )


def split_in_two(text: str) -> str:
    """``text`` broken at the space nearest its middle: two balanced lines, or ``text`` itself when
    it has no space to break at."""
    spaces = [index for index, char in enumerate(text) if char == " "]
    if not spaces:
        return text
    cut = min(spaces, key=lambda index: abs(index - len(text) / 2.0))
    return f"{text[:cut]}\n{text[cut + 1 :]}"


def fit_ylabels(
    fig: matplotlib.figure.Figure,
    axes: Sequence[matplotlib.axes.Axes],
    panel_height_in: float,
    type_: plotstyle.TypeScale | None = None,
) -> None:
    """Keep every Y label within its own panel's height: broken onto two lines, then stepped down
    to its floor (:func:`min_text_pt`). A label still too tall at the floor is logged; the caller
    has to shorten it."""
    type_ = author_type() if type_ is None else type_
    renderer = plotstyle.renderer_of(fig)
    for ax in axes:
        label = ax.yaxis.label
        if not label.get_text() or label.get_window_extent(renderer).height / fig.dpi <= panel_height_in:
            continue
        label.set_text(split_in_two(label.get_text()))
        size = float(label.get_fontsize())
        floor = min_text_pt(type_, size)
        while label.get_window_extent(renderer).height / fig.dpi > panel_height_in and size > floor:
            size = max(floor, size - 0.25)
            label.set_fontsize(size)
        if label.get_window_extent(renderer).height / fig.dpi > panel_height_in:
            LOG.warning(
                "per_kernel: the Y label %r is taller than its panel at the %.2fpt floor", label.get_text(), size
            )


#: The least gap between two stacked panels, in inches; :func:`fit_canvas` widens it to whatever the
#: lower panel prints above its frame (its summary statistic).
STACK_GAP_IN: float = 0.2

#: The band above and below the panels while :func:`fit_canvas` measures, in inches, replaced by
#: the measured bands afterwards.
PROBE_BAND_IN: float = 0.5


def fit_canvas(
    fig: matplotlib.figure.Figure,
    axes: Sequence[matplotlib.axes.Axes],
    title: str,
    legend: Sequence[matplotlib.artist.Artist],
    type_: plotstyle.TypeScale,
    panel_height_in: float = PANEL_HEIGHT_IN,
    pitch_in: float | None = None,
    height_in: float | None = None,
) -> None:
    """Size the canvas around panels of ``panel_height_in`` each, every band measured from what it prints;
    ``pitch_in`` sets the width from the kernel pitch, ``height_in`` fixes the height instead."""
    # Measure with every panel already at its final height: a rotated Y label is centred on its
    # frame, so a shorter probe frame would bill it for a band the final panel never draws.
    probe = len(axes) * panel_height_in + (len(axes) - 1) * STACK_GAP_IN + 2.0 * PROBE_BAND_IN
    fig.set_size_inches(float(fig.get_size_inches()[0]), probe)
    fig.subplots_adjust(
        top=1.0 - PROBE_BAND_IN / probe, bottom=PROBE_BAND_IN / probe, hspace=STACK_GAP_IN / panel_height_in
    )
    fig.canvas.draw()
    fit_ylabels(fig, axes, panel_height_in, type_)
    left = max(plotstyle.left_protrusion_in(fig, ax) for ax in axes) + CHROME_PAD_IN
    right = max(plotstyle.right_protrusion_in(fig, ax) for ax in axes) + CHROME_PAD_IN
    if pitch_in is not None:
        low, high = axes[0].get_xlim()
        fig.set_size_inches(left + (high - low) * pitch_in + right, float(fig.get_size_inches()[1]))
    width = float(fig.get_size_inches()[0])
    fig.subplots_adjust(left=left / width, right=1.0 - right / width)
    floor = min_text_pt(type_, type_.annotation_pt)
    if plotstyle.crowded_at(fig, [axes[-1]], floor):
        # A rotated name folded on two lines is two lines wide: too wide for its column even at the floor.
        # textwrap folds after a hyphen (keeping it) or at a space (dropping it): undo each as it was made.
        axes[-1].set_xticklabels(
            [label.get_text().replace("-\n", "-").replace("\n", " ") for label in axes[-1].get_xticklabels()]
        )
    plotstyle.shrink_crowded_ticks(fig, [axes[-1]], type_.annotation_pt, floor)
    names = plotstyle.below_protrusion_in(fig, axes[-1])
    above = [plotstyle.above_protrusion_in(fig, ax) for ax in axes]
    top = (plotstyle.TITLE_BAND_IN if title else 0.0) + max(above[0], 0.0) + CHROME_PAD_IN
    gap = max([STACK_GAP_IN, *(value + CHROME_PAD_IN for value in above[1:])])
    body = (axes[0].get_position().x0, axes[0].get_position().x1)
    key = (
        plotstyle.legend_below(fig, legend, y=0.005, fontsize=type_.legend_pt, markerscale=1.0, span=body)
        if legend
        else 0.0
    )
    bottom = names + CHROME_PAD_IN + (key + CHROME_PAD_IN if legend else 0.0)
    if height_in is not None:
        panel_height_in = (height_in - top - bottom - (len(axes) - 1) * gap) / len(axes)
    height = top + len(axes) * panel_height_in + (len(axes) - 1) * gap + bottom
    fig.set_size_inches(width, height)
    fig.subplots_adjust(top=1.0 - top / height, bottom=bottom / height, hspace=gap / panel_height_in)
    if title:
        # The figure's own type scale: a print-size save refuses a title past it.
        plotstyle.title(fig, title, type_.title_pt)


def run_cells(runs: pd.DataFrame, kernels: Sequence[str]) -> tuple[KernelCell, ...]:
    """One cell per kernel of ``kernels`` that ONE setup's :func:`population_answers.designed_runs` rows ran: its
    runs in run order, and its graded runs' values (unsolved at 1x) as the episodes its box is over."""
    cells: list[KernelCell] = []
    for kernel in kernels:
        mine = runs.loc[runs["kernel"] == kernel].sort_values(
            ["run_root", "job", population.SLOT_COLUMN], kind="stable"
        )
        if mine.empty:
            continue
        made = tuple(
            Run(
                int(index),
                float(value) if state == population_answers.RunState.SOLVED else population.NOT_DELIVERED,
                state,
            )
            for index, value, state in zip(
                mine[population.SLOT_COLUMN].tolist(),
                mine["speedup"].tolist(),
                mine[population_answers.RUN_STATE_COLUMN].tolist(),
                strict=True,
            )
        )
        graded = tuple(sorted(run.value for run in made if run.state not in OPEN_LABELS))
        cells.append(KernelCell(kernel, graded, runs=made))
    return tuple(cells)


def save(fig: matplotlib.figure.Figure, out: pathlib.Path, print_size: bool = False) -> pathlib.Path:
    """Write ``fig`` at its own canvas (:func:`fit_canvas` measured it), so a figure drawn at a
    ``width_in`` is placed at exactly that width rather than a tight crop of its ink; ``print_size``
    refuses type off the print scale (:func:`~hpcagent_bench.stats.style.print_type_violations`)."""
    return plotstyle.save(fig, out.with_suffix(""), fixed=True, print_size=print_size)
