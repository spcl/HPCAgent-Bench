# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Weak- and strong-scaling figures for the distributed track, drawn from the extracted observations' ``scaling``
rows. Every point goes through :func:`hpcagent_bench.harness.metric.scaling_point` (eta is never redefined here);
aggregates are geomeans with 95% intervals, drawn only at a P every kernel and input behind them was measured at; the
torch.distributed baseline is the :data:`TORCH_DIST_SETUP` series."""

import dataclasses
import enum
import math
from collections.abc import Iterable, Sequence
from typing import NamedTuple, TypedDict

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hpcagent_agent.coded import Coded
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter
from matplotlib.typing import LineStyleType

from hpcagent_bench import study_tags
from hpcagent_bench.harness import metric, mpi_sizing
from hpcagent_bench.results.observation_columns import RowKind
from hpcagent_bench.stats import distribution, labels, palette, population, rules, summary, theme
from hpcagent_bench.stats import style as plotstyle
from hpcagent_bench.stats.figures.series import TORCH_DIST_SETUP, SeriesStyle, series_style, torch_dist_style

__all__ = [
    "AGENT_LINE_SCALE",
    "CHROME_IN",
    "EFFICIENCY_RTOL",
    "GEOMEAN_LABEL",
    "IDEAL_LABEL",
    "MIN_CURVE_POINTS",
    "MODES",
    "PANEL_HEIGHT_IN",
    "PRINT_PANEL_HEIGHT_IN",
    "RANKS_PER_NODE",
    "RANK_MARGIN",
    "REQUIRED_COLUMNS",
    "SMALL_MULTIPLE_COLUMNS",
    "SMALL_MULTIPLE_TITLE_PT",
    "TORCH_DIST_LABEL",
    "Curve",
    "Point",
    "Quantity",
    "ReferenceStyle",
    "SummaryRow",
    "aggregate_holes",
    "axis_label",
    "baseline_anchored",
    "canvas_height",
    "cell",
    "common_kernels",
    "curves",
    "disagreements",
    "draw_series",
    "drawable",
    "drawn_ends",
    "drop_reason",
    "dropped_points",
    "dropped_table",
    "figure_efficiency",
    "figure_modes",
    "figure_per_kernel",
    "figure_speedup",
    "figure_summary",
    "hole_reason",
    "ideal_mark",
    "kernel_panels",
    "label_of",
    "measured_axis",
    "mode_label",
    "mode_of",
    "modes_in",
    "number",
    "packet_of",
    "panel_curves",
    "panel_kernels",
    "panel_title",
    "place_legend",
    "point_of",
    "points_table",
    "rank_axis",
    "rank_ticks",
    "refuse_shared_lines",
    "restrict",
    "scaling_rows",
    "series",
    "series_handles",
    "series_keys",
    "series_label",
    "shared_ranks",
    "single_point_curves",
    "small_multiples",
    "small_title_pt",
    "summary_mark",
    "summary_panel",
    "summary_rows",
    "text_cell",
    "title_panels",
    "type_axes",
    "where_of",
]


#: The two scaling laws, in panel order.
MODES: tuple[str, ...] = ("weak", "strong")

#: Columns a scaling row cannot be read without. ``scaling_work_ratio`` is optional (absent means the
#: weak problem grew EXACTLY, r = P, which is :func:`metric.ideal_speedup`'s own ``None``), and so
#: are ``scaling_nodes``, ``scaling_mode`` and ``scaling_note``.
REQUIRED_COLUMNS: tuple[str, ...] = (
    "row_kind",
    "setup",
    "kernel",
    "scaling_ranks",
    "scaling_ranked_ns",
    "scaling_single_rank_ns",
)

#: The torch.distributed baseline curve's legend label; its pseudo-setup and look are
#: :mod:`hpcagent_bench.stats.figures.series`'s.
TORCH_DIST_LABEL: str = "PyTorch Distributed"

#: Ranks per node on the track's machine, used ONLY to fill an unrecorded ``scaling_nodes`` (recorded wins).
RANKS_PER_NODE: int = 4

#: Fewest points a curve needs; a single point is counted and named (:func:`single_point_curves`), never drawn.
MIN_CURVE_POINTS: int = 2

#: A single panel's height in inches, and the extra the chrome (ticks, axis labels, legend) needs.
PANEL_HEIGHT_IN: float = 2.4
CHROME_IN: float = 1.35
#: The same at print size (``plotting.type.print``): the shared print body height.
PRINT_PANEL_HEIGHT_IN: float = 1.1

#: The small-multiple grid's columns.
SMALL_MULTIPLE_COLUMNS: int = 5

#: Point size of a small multiple's kernel name at authoring size (smaller than the scale, so neighbours do not
#: overprint); tick size at print size.
SMALL_MULTIPLE_TITLE_PT: float = 9.0


def canvas_height(type_: plotstyle.TypeScale, rows: int = 1) -> float:
    """The figure height before its legend: ``rows`` panels plus the axis chrome, per type scale."""
    if type_ == plotstyle.type_scale("print"):
        return PRINT_PANEL_HEIGHT_IN * rows + theme.print_body_height() - PRINT_PANEL_HEIGHT_IN
    return PANEL_HEIGHT_IN * rows + CHROME_IN


def small_title_pt(type_: plotstyle.TypeScale) -> float:
    """A small multiple's kernel name size under ``type_``."""
    return type_.tick_pt if type_ == plotstyle.type_scale("print") else SMALL_MULTIPLE_TITLE_PT


#: How close a recorded ``scaling_point_efficiency`` must sit to the one :func:`metric.scaling_point` computes
#: before :func:`disagreements` reports the row. A relative tolerance, because eta is a ratio.
EFFICIENCY_RTOL: float = 1e-6


#: What a figure draws: the efficiency eta(P), or the (work-scaled) speedup sigma(P).
class Quantity(Coded):
    """What a scaling panel puts on Y."""

    EFFICIENCY = enum.auto()
    SPEEDUP = enum.auto()


@dataclasses.dataclass(frozen=True, slots=True)
class Point:
    """One rank count on one (setup, kernel) curve, already through :func:`metric.scaling_point`."""

    ranks: int
    nodes: int
    mode: str
    single_rank_ns: int
    ranked_ns: int
    achieved_speedup: float  # sigma(P) = T(1)/T(P)
    ideal_speedup: float  # sigma*(P): P for strong, P/r for weak
    efficiency: float  # eta(P) = sigma(P) / sigma*(P)
    work_ratio: float  # r = W(N_P)/W(N_1); P when a weak row grew exactly, 1.0 for strong

    def value(self, quantity: Quantity) -> float:
        """The number a figure of ``quantity`` puts on Y: for a WEAK point's speedup the work-scaled r * T(1)/T(P)
        (Gustafson), whose ideal is P like strong scaling's."""
        if quantity == Quantity.EFFICIENCY:
            return self.efficiency
        return self.achieved_speedup * self.work_ratio


@dataclasses.dataclass(frozen=True, slots=True)
class Curve:
    """One (setup, kernel, mode) scaling curve; ``dropped`` is ``(P, reason)`` per unmeasured rank count, a HOLE
    in the curve, never a zero."""

    setup: str
    model: str
    kernel: str
    mode: str
    points: tuple[Point, ...]
    dropped: tuple[tuple[int, str], ...] = ()

    @property
    def ranks(self) -> tuple[int, ...]:
        """The rank counts of the curve's points."""
        return tuple(point.ranks for point in self.points)

    def mean_efficiency(self) -> float:
        """geomean_P eta(P) over the measured points; NaN when there are none."""
        values = [point.efficiency for point in self.points if point.efficiency > 0]
        return summary.geomean(values) if values else math.nan


#: An LLM series' line width relative to the type scale's (the torch.distributed baseline keeps full width).
AGENT_LINE_SCALE: float = 0.9


def panel_title(kernel: str, kernels: Sequence[str]) -> str:
    """A kernel name without the prefix every panel shares (``dist_sdpa`` -> ``sdpa``), stripped only at an
    underscore and only when EVERY name has it."""
    head = kernel.split("_", maxsplit=1)[0] + "_"
    if len(kernels) > 1 and all(name.startswith(head) for name in kernels):
        return kernel[len(head) :]
    return kernel


def label_of(model: str) -> str:
    """The legend spelling of a model (of the torch.distributed baseline: :data:`TORCH_DIST_LABEL`)."""
    return TORCH_DIST_LABEL if model == TORCH_DIST_SETUP else study_tags.model_name(model)


def packet_of(curve: "Curve") -> str:
    """The packet a curve's setup ran; empty for the control."""
    return study_tags.packet_of(curve.setup)


def series_label(packet: str, model: str) -> str:
    """The legend spelling of one (packet, model) series; the torch.distributed baseline runs no
    packet, so it is named alone."""
    if model == TORCH_DIST_SETUP:
        return label_of(model)
    return f"{label_of(model)}, {study_tags.packet_name(packet)}"


def series_keys(pairs: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """``(packet, model)`` pairs in draw order: packets in registry order (control first), then models."""
    pairs = list(dict.fromkeys(pairs))
    packets = ["", *palette.in_order({packet for packet, _ in pairs if packet}, kind="packets")]
    models = palette.in_order({model for _, model in pairs})
    return sorted(pairs, key=lambda pair: (packets.index(pair[0]), models.index(pair[1])))


def series_handles(curves_: Sequence["Curve"], line_width: float | None = None, counted: bool = False) -> list[Line2D]:
    """One legend entry per (packet, model) over EVERY panel's curves, in draw order; ``counted`` appends each
    series' kernel count (each geomean is over its own n)."""
    line_width = plotstyle.type_scale("author").line_width if line_width is None else line_width
    keys = series_keys((packet_of(curve), curve.model) for curve in curves_)
    kernels = {key: {c.kernel for c in curves_ if (packet_of(c), c.model) == key} for key in keys}
    return [
        Line2D(
            [], [], linewidth=line_width * (1.0 if key[1] == TORCH_DIST_SETUP else AGENT_LINE_SCALE), **series_style(*key),
            label=series_label(*key) + (f" (n={len(kernels[key])})" if counted else ""),
        )
        for key in keys
    ]  # fmt: skip


def place_legend(
    fig: matplotlib.figure.Figure,
    handles: Sequence[Line2D],
    axes: Sequence[matplotlib.axes.Axes],
    type_: plotstyle.TypeScale | None = None,
    xlabel: str = "",
) -> None:
    """The shared legend under the figure. The canvas GROWS by the legend's height, so the panels keep
    their size, and the bottom margin is what the lowest axes' tick labels and axis label measure.
    ``xlabel`` is one X label for every column, set between the tick labels and the legend."""
    type_ = plotstyle.type_scale("author") if type_ is None else type_
    width, body = (float(value) for value in fig.get_size_inches())
    below = max(plotstyle.below_protrusion_in(fig, ax) for ax in axes) + 0.04
    label_in = type_.label_pt * 1.5 / plotstyle.POINTS_PER_INCH if xlabel else 0.0
    below += label_in
    height = plotstyle.legend_below(fig, handles, ncol=2, y=0.01, fontsize=type_.legend_pt, markerscale=1.0)
    top = fig.subplotpars.top * body
    fig.set_size_inches(width, body + height)
    fig.subplots_adjust(bottom=(height + below) / (body + height), top=(top + height) / (body + height))
    if xlabel:
        fig.text(0.5, (height + 0.02) / (body + height), xlabel, ha="center", va="bottom", fontsize=type_.label_pt)


def type_axes(ax: matplotlib.axes.Axes, type_: plotstyle.TypeScale) -> None:
    """Tick label size under ``type_``."""
    ax.tick_params(axis="both", labelsize=type_.tick_pt)


def mode_of(setup: str, recorded: object = "") -> str:
    """The scaling law a row was graded under: what it recorded, else what its setup name says."""
    text = str(recorded).strip().lower()
    if text in MODES:
        return text
    padded = f"-{setup}-"
    for mode in MODES:
        if f"-{mode}-" in padded:
            return mode
    return ""


def cell(row: pd.Series, name: str, default: float = math.nan) -> float:
    """``row[name]`` as a float; ``default`` when the column is absent or the cell is the extractor's blank / NaN
    "not recorded". Garbage text is refused by name, not read as a blank: that would turn a broken column into a
    hole with a plausible-sounding reason."""
    if name not in row.index:
        return default
    value = row[name]
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none"):
        return default
    try:
        parsed = float(text)
    except ValueError as exc:
        raise rules.FigureInputError(f"{where_of(row, name)} holds {value!r}, not a number") from exc
    if math.isnan(parsed):
        return default
    if not math.isfinite(parsed):
        raise rules.FigureInputError(f"{where_of(row, name)} holds {value!r}, not a finite number")
    return parsed


def text_cell(row: pd.Series, name: str) -> str:
    """``row[name]`` as a stripped string; empty when absent or NaN."""
    if name not in row.index:
        return ""
    value = row[name]
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def where_of(row: pd.Series, column: str) -> str:
    """``column`` on this row, named by the setup and kernel a reader can find in the observations table."""
    return f"column {column!r} of setup {text_cell(row, 'setup')!r} / kernel {text_cell(row, 'kernel')!r}"


def scaling_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame's per-P scaling rows, one grade per (setup, kernel, mode): the LATEST ``ts_ms`` (a re-grade
    replaces, never pools). An empty frame is a normal state; a frame holding scaling columns but missing a
    required one, an unnamed law or an unparseable stamp is refused by name."""
    if frame.empty:
        return frame.iloc[0:0]
    rules.require_columns(frame, ("row_kind",), "scaling rows")
    # A judge grade row keeps its own row kind (submission / attempt), so the two never mix in one selection.
    rows = frame.loc[frame["row_kind"].astype(str) == RowKind.SCALING.text].copy()
    if rows.empty:
        return rows
    rules.require_columns(rows, REQUIRED_COLUMNS, "scaling rows")
    setups = [str(setup) for setup in rows["setup"].tolist()]
    if "scaling_mode" in rows.columns:
        rules.require_values(rows["scaling_mode"], MODES, "scaling rows (scaling_mode)")
        stated = rows["scaling_mode"].tolist()
    else:
        stated = [""] * len(setups)
    rows["scaling_mode"] = [mode_of(setup, mode) for setup, mode in zip(setups, stated, strict=False)]
    rules.require_values(rows["scaling_mode"], MODES, "scaling rows (named scaling_mode)")
    if "ts_ms" not in rows.columns:
        return rows
    rows = baseline_anchored(rows)
    # An unparseable or blank stamp used to sort oldest rather than dropping the row: a stale grade then won.
    stamps = pd.Series(pd.to_numeric(population.series_of(rows, "ts_ms"), errors="coerce"), index=rows.index)
    finite = np.isfinite(stamps.to_numpy(dtype=float, na_value=math.nan))
    if not finite.all():
        position = int(np.flatnonzero(~finite)[0])
        raise rules.FigureInputError(
            f"{where_of(rows.iloc[position], 'ts_ms')} holds a stamp that is not a finite number"
        )
    rows["scaling_ts"] = stamps
    newest = rows.groupby(["setup", "kernel", "scaling_mode"])["scaling_ts"].transform("max")
    return rows.loc[rows["scaling_ts"] == newest].drop(columns=["scaling_ts"])


def baseline_anchored(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with each torch.distributed baseline curve made whole: one curve is one
    (``episode_id`` = stack, kernel, law) group, whose points several grade DBs may hold. Every point
    gets the group's P=1 time as ``scaling_single_rank_ns`` (blank when P=1 was not timed: no anchor, every
    point a hole) and the group's newest stamp as ``ts_ms``, so the latest-curve rule keeps or drops
    the curve whole."""
    if TORCH_DIST_SETUP not in set(rows["setup"].astype(str)):
        return rows
    rows = rows.copy()
    records = rows.to_dict("records")
    anchors: dict[tuple[str, str, str], float] = {}
    stamps: dict[tuple[str, str, str], float] = {}
    for record in records:
        if str(record["setup"]) != TORCH_DIST_SETUP:
            continue
        key = (str(record["episode_id"]), str(record["kernel"]), str(record["scaling_mode"]))
        where = f"setup {record['setup']!r} / kernel {record['kernel']!r}"
        stamps[key] = max(stamps.get(key, 0.0), number(record["ts_ms"], "ts_ms", where))
        time_ns = number(record["scaling_ranked_ns"], "scaling_ranked_ns", where)
        if number(record["scaling_ranks"], "scaling_ranks", where) == 1 and time_ns > 0:
            anchors[key] = time_ns
    single: list[object] = []
    stamped: list[object] = []
    for record in records:
        key = (str(record["episode_id"]), str(record["kernel"]), str(record["scaling_mode"]))
        baseline = str(record["setup"]) == TORCH_DIST_SETUP
        single.append(anchors.get(key, "") if baseline else record.get("scaling_single_rank_ns", ""))
        stamped.append(stamps[key] if baseline else record["ts_ms"])
    rows["scaling_single_rank_ns"] = pd.Series(single, index=rows.index, dtype=object)
    rows["ts_ms"] = pd.Series(stamped, index=rows.index, dtype=object)
    return rows


def number(value: object, column: str, where: str = "") -> float:
    """A scaling cell as a float: 0.0 is the schema's own "not recorded" value (blank / NaN in a CSV). Garbage
    text is refused by name, not quietly read as zero -- that would hide a broken extraction column."""
    text = "" if value is None else str(value).strip()
    if not text or text.lower() in ("nan", "none"):
        return 0.0
    try:
        parsed = float(text)
    except ValueError as exc:
        raise rules.FigureInputError(
            f"{where or 'scaling row'}: column {column!r} holds {value!r}, not a number"
        ) from exc
    if math.isnan(parsed):
        return 0.0
    if not math.isfinite(parsed):
        raise rules.FigureInputError(
            f"{where or 'scaling row'}: column {column!r} holds {value!r}, not a finite number"
        )
    return parsed


def point_of(row: pd.Series, mode: str) -> Point | None:
    """One :class:`Point` from a scaling row via :func:`metric.scaling_point`, or None without a usable
    measurement."""
    ranks_value = cell(row, "scaling_ranks")
    if math.isnan(ranks_value):
        raise rules.FigureInputError(f"{where_of(row, 'scaling_ranks')} is blank; a scaling row must name its P")
    ranks = int(ranks_value)
    t1, tp = cell(row, "scaling_single_rank_ns", 0.0), cell(row, "scaling_ranked_ns", 0.0)
    if ranks < 1 or not (t1 > 0 and tp > 0):
        return None
    ratio = cell(row, "scaling_work_ratio")
    work_ratio = None if math.isnan(ratio) or ratio <= 0 else ratio
    graded = metric.scaling_point(mpi_sizing.ScalingLaw.parse(mode), ranks, int(t1), int(tp), work_ratio=work_ratio)
    nodes = int(cell(row, "scaling_nodes", 0.0)) or -(-ranks // RANKS_PER_NODE)
    return Point(
        ranks=graded.ranks,
        nodes=nodes,
        mode=mode,
        single_rank_ns=graded.single_rank_ns,
        ranked_ns=graded.ranked_ns,
        achieved_speedup=graded.achieved_speedup,
        ideal_speedup=graded.ideal_speedup,
        efficiency=graded.efficiency,
        work_ratio=work_ratio if work_ratio is not None else (float(ranks) if mode == "weak" else 1.0),
    )


def drop_reason(row: pd.Series) -> str:
    """Why a row carries no measurement: its recorded note, else a plain statement that it has none."""
    note = text_cell(row, "scaling_note") or text_cell(row, "reason")
    return note or "no measured time recorded at this P"


def folded_point(points: Sequence[Point]) -> Point:
    """One P of a law swept from several graded inputs: the geomean over the inputs of every ratio and
    time (each input's own anchor T(1) stays inside its own ratios)."""
    first = points[0]
    if len(points) == 1:
        return first

    def mean(values: Iterable[float]) -> float:
        return summary.geomean([float(v) for v in values])

    return dataclasses.replace(
        first,
        nodes=max(point.nodes for point in points),
        single_rank_ns=round(mean(point.single_rank_ns for point in points)),
        ranked_ns=round(mean(point.ranked_ns for point in points)),
        achieved_speedup=mean(point.achieved_speedup for point in points),
        ideal_speedup=mean(point.ideal_speedup for point in points),
        efficiency=mean(point.efficiency for point in points),
        work_ratio=mean(point.work_ratio for point in points),
    )


def curves(frame: pd.DataFrame) -> list[Curve]:
    """Every (setup, kernel, mode) curve in the frame, ascending in P, with its dropped points; several graded inputs
    of one law fold per P by geomean (:func:`folded_point`), a P some input was not measured at being a hole: a fold
    over the inputs that survived would read as an improvement. An empty or column-less frame yields []."""
    rows = scaling_rows(frame)
    if rows.empty:
        return []
    out: list[Curve] = []
    for key, group in rows.groupby(["setup", "kernel", "scaling_mode"], sort=True):
        setup, kernel, mode = population.key_parts(key, 3)
        by_rank: dict[int, list[Point]] = {}
        measured: dict[int, set[str]] = {}
        inputs: set[str] = set()
        dropped: list[tuple[int, str]] = []
        for index in range(len(group)):
            row = group.iloc[index]
            point = point_of(row, str(mode))
            label = text_cell(row, "scaling_input")
            inputs |= {label} - {""}
            if point is None:
                reason = drop_reason(row)
                dropped.append((int(cell(row, "scaling_ranks", 0.0)), f"{label}: {reason}" if label else reason))
            else:
                by_rank.setdefault(point.ranks, []).append(point)
                measured.setdefault(point.ranks, set()).add(label)
        for ranks, found in measured.items():
            if missing := sorted(inputs - found):
                del by_rank[ranks]
                dropped.append((ranks, f"not drawn: no time for input {', '.join(missing)}"))
        points = [folded_point(found) for found in by_rank.values()]
        model = (
            TORCH_DIST_SETUP
            if setup == TORCH_DIST_SETUP
            else text_cell(group.iloc[0], "model") or study_tags.model_of(str(setup))
        )
        out.append(
            Curve(
                setup=str(setup),
                model=model,
                kernel=str(kernel),
                mode=str(mode),
                points=tuple(sorted(points, key=lambda p: p.ranks)),
                dropped=tuple(sorted(dropped)),
            )
        )
    return out


def drawable(curves_: Sequence[Curve]) -> list[Curve]:
    """The curves with enough points to have a slope (:data:`MIN_CURVE_POINTS`)."""
    return [curve for curve in curves_ if len(curve.points) >= MIN_CURVE_POINTS]


def single_point_curves(curves_: Sequence[Curve]) -> list[Curve]:
    """The curves DROPPED for holding one point or none -- counted and named, never drawn."""
    return [curve for curve in curves_ if len(curve.points) < MIN_CURVE_POINTS]


def dropped_points(curves_: Sequence[Curve]) -> list[tuple[str, str, str, int, str]]:
    """``(setup, kernel, mode, P, reason)`` for every rank count the sweep did not measure."""
    return [(c.setup, c.kernel, c.mode, p, why) for c in curves_ for p, why in c.dropped]


def disagreements(frame: pd.DataFrame, tolerance: float = EFFICIENCY_RTOL) -> list[tuple[str, str, int, float, float]]:
    """``(setup, kernel, P, recorded, recomputed)`` wherever a recorded ``scaling_point_efficiency`` differs from
    :func:`metric.scaling_point` on the same times; empty when the column is absent."""
    rows = scaling_rows(frame)
    if rows.empty or "scaling_point_efficiency" not in rows.columns:
        return []
    out: list[tuple[str, str, int, float, float]] = []
    for index in range(len(rows)):
        row = rows.iloc[index]
        recorded = cell(row, "scaling_point_efficiency")
        point = point_of(row, str(row["scaling_mode"]))
        if point is None or math.isnan(recorded):
            continue
        if not math.isclose(recorded, point.efficiency, rel_tol=tolerance):
            out.append((str(row["setup"]), str(row["kernel"]), point.ranks, recorded, point.efficiency))
    return out


def shared_ranks(curves_: Sequence[Curve]) -> tuple[int, ...]:
    """The rank counts every one of ``curves_`` was measured at, ascending: where an aggregate over them is defined."""
    return tuple(sorted(set.intersection(*(set(curve.ranks) for curve in curves_)))) if curves_ else ()


def aggregate_holes(curves_: Sequence[Curve]) -> list[tuple[str, str, int, tuple[str, ...]]]:
    """``(setup, mode, P, kernels)`` for every P some drawable kernel of a setup was measured at and ``kernels`` were
    not: the setup's geomean is not drawn there."""
    grouped: dict[tuple[str, str], list[Curve]] = {}
    for curve in drawable(curves_):
        grouped.setdefault((curve.setup, curve.mode), []).append(curve)
    return [
        (setup, mode, ranks, missing)
        for (setup, mode), part in sorted(grouped.items())
        for ranks in rank_axis(part)
        if (missing := tuple(curve.kernel for curve in part if ranks not in curve.ranks))
    ]


def refuse_shared_lines(curves_: Sequence[Curve]) -> None:
    """Refuse two setups one line or mark would stand for (one model and packet under one law: a HIP and a Triton
    setup), naming them."""
    lines: dict[tuple[str, str, str], set[str]] = {}
    for curve in curves_:
        lines.setdefault((curve.mode, packet_of(curve), curve.model), set()).add(curve.setup)
    shared = [", ".join(sorted(setups)) for setups in lines.values() if len(setups) > 1]
    if shared:
        raise rules.FigureInputError(
            f"one line would average several setups: {'; '.join(shared)}; draw them apart (--setups)"
        )


def common_kernels(curves_: Sequence[Curve], mode: str) -> set[str]:
    """The kernels EVERY setup of ``mode`` has a drawable curve for (the torch.distributed baseline excluded), so
    overlays compare one kernel set."""
    per_setup: dict[str, set[str]] = {}
    for curve in drawable(curves_):
        if curve.mode == mode and curve.setup != TORCH_DIST_SETUP:
            per_setup.setdefault(curve.setup, set()).add(curve.kernel)
    if not per_setup:
        return set()
    return set.intersection(*per_setup.values())


def restrict(curves_: Sequence[Curve], mode: str, kernels: Iterable[str]) -> list[Curve]:
    """``mode``'s drawable curves over ``kernels`` only."""
    keep = set(kernels)
    return [curve for curve in drawable(curves_) if curve.mode == mode and curve.kernel in keep]


def rank_axis(curves_: Sequence[Curve]) -> tuple[int, ...]:
    """The rank counts the panels tick, ascending: the ones actually measured."""
    return tuple(sorted({point.ranks for curve in curves_ for point in curve.points}))


def series(curves_: Sequence[Curve], quantity: Quantity) -> dict[int, summary.Interval]:
    """Per rank count every given curve was measured at (:func:`shared_ranks`), the GEOMEAN over the curves' kernels
    and its 95% interval."""
    values = [{point.ranks: point.value(quantity) for point in curve.points} for curve in curves_]
    return {ranks: summary.geomean_interval([one[ranks] for one in values]) for ranks in shared_ranks(curves_)}


def rank_ticks(ax: matplotlib.axes.Axes, ranks: Sequence[int]) -> None:
    """A log2 P axis ticked at exactly the measured rank counts (fixed, not located), labelled as plain integers."""
    if not ranks:
        return
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([float(p) for p in ranks]))
    ax.xaxis.set_major_formatter(FixedFormatter([str(p) for p in ranks]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlim(ranks[0] / RANK_MARGIN, ranks[-1] * RANK_MARGIN)


def measured_axis(ax: matplotlib.axes.Axes, quantity: Quantity) -> None:
    """Grid, scale and ticks for Y, the axis carrying the measurement. The ruling and the 1x reference are the
    shared :mod:`~hpcagent_bench.stats.distribution` marks, not this figure's own chrome."""
    if quantity == Quantity.SPEEDUP:
        # log10 with 1-2-5 ticks: anchored at PyTorch, a speedup can span several decades.
        ax.set_yscale("log", base=plotstyle.LOG_BASE)
        plotstyle.value_axis(ax, "y", log_base=plotstyle.LOG_BASE)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}x"))
        distribution.unity_line(ax)
    else:
        ax.set_ylim(bottom=0.0)
        plotstyle.value_axis(ax, "y")
    distribution.grid(ax, "major", "y")


#: How far past the first and last measured P a panel's X axis runs, as a factor.
RANK_MARGIN: float = 1.3

#: The speedup bound's key entry: ideal scaling of the one-GPU baseline, not of the submission.
IDEAL_LABEL: str = "Ideal Scaling of the PyTorch Baseline"


class ReferenceStyle(TypedDict):
    """The matplotlib keywords the ideal reference line is drawn with."""

    color: str
    linewidth: float
    linestyle: LineStyleType
    zorder: float


def ideal_mark(ax: matplotlib.axes.Axes, quantity: Quantity, ranks: Sequence[int]) -> Line2D:
    """The ideal reference: eta = 1, or sigma = P. Returns its legend handle."""
    style: ReferenceStyle = {"color": plotstyle.REFERENCE, "linewidth": 1.1, "linestyle": (0, (4, 3)), "zorder": 2}
    if quantity == Quantity.EFFICIENCY:
        ax.axhline(1.0, **style)
        return Line2D([], [], label="Ideal (Efficiency = 1)", **style)
    # Border to border: the bound is a line through the anchor, not a curve through the measured P.
    xs = [ranks[0] / RANK_MARGIN, ranks[-1] * RANK_MARGIN] if ranks else []
    ax.plot(xs, xs, **style)
    return Line2D([], [], label=IDEAL_LABEL, **style)


def draw_series(
    ax: matplotlib.axes.Axes,
    points: dict[int, summary.Interval],
    style: SeriesStyle,
    label: str,
    band: bool = True,
    type_: plotstyle.TypeScale | None = None,
    linestyle: LineStyleType = "-",
) -> None:
    """One series' line: the per-P geomean, its marks, and its interval as a band."""
    type_ = plotstyle.type_scale("author") if type_ is None else type_
    if not points:
        return
    xs = [float(p) for p in sorted(points)]
    ys = [points[int(p)].point for p in xs]
    ax.plot(
        xs, ys, linewidth=type_.line_width, linestyle=linestyle, markersize=type_.marker_size, label=label,
        zorder=5, **style,
    )  # fmt: skip
    if not band:
        return
    low = [points[int(p)].low for p in xs]
    high = [points[int(p)].high for p in xs]
    ax.fill_between(xs, low, high, color=style["color"], alpha=0.16, linewidth=0.0, zorder=3)


def panel_curves(
    ax: matplotlib.axes.Axes,
    curves_: Sequence[Curve],
    quantity: Quantity,
    ranks: Sequence[int],
    band: bool = True,
    type_: plotstyle.TypeScale | None = None,
) -> Line2D:
    """One panel: an ideal reference, one aggregated line per (packet, model) and the torch.distributed
    baseline dashed. Returns the ideal's legend handle; the series' are :func:`series_handles`'."""
    type_ = plotstyle.type_scale("author") if type_ is None else type_
    ideal = ideal_mark(ax, quantity, ranks)
    agents = [curve for curve in curves_ if curve.model != TORCH_DIST_SETUP]
    agent_type = dataclasses.replace(type_, line_width=type_.line_width * AGENT_LINE_SCALE)
    for packet, model in series_keys((packet_of(curve), curve.model) for curve in agents):
        part = [curve for curve in agents if curve.model == model and packet_of(curve) == packet]
        style, label = series_style(packet, model), series_label(packet, model)
        draw_series(ax, series(part, quantity), style, label, band=band, type_=agent_type)
    baseline = [curve for curve in curves_ if curve.model == TORCH_DIST_SETUP]
    draw_series(ax, series(baseline, quantity), torch_dist_style(), TORCH_DIST_LABEL, band, type_, "--")
    rank_ticks(ax, ranks)
    measured_axis(ax, quantity)
    type_axes(ax, type_)
    plotstyle.despine(ax)
    return ideal


def axis_label(quantity: Quantity, mode: str) -> str:
    """The Y label: what was measured, and under which scaling law."""
    if quantity == Quantity.EFFICIENCY:
        return "Parallel Efficiency $\\eta(P)$"
    return "Work-Scaled Speedup\nover PyTorch (1 GPU)" if mode == "weak" else "Speedup over\nPyTorch (1 GPU)"


def modes_in(modes: set[str]) -> list[str]:
    """The scaling laws among ``modes``, in panel order (:data:`MODES`)."""
    return [mode for mode in MODES if mode in modes]


def mode_label(mode: str) -> str:
    """A panel's own name, in the shared Title Case spelling (:func:`labels.panel_title`)."""
    if mode not in MODES:
        raise ValueError(f"unknown scaling law {mode!r}; known: {', '.join(MODES)}")
    return labels.panel_title(f"{mode} scaling")


def title_panels(axes: Iterable[matplotlib.axes.Axes], names: Sequence[str], type_: plotstyle.TypeScale) -> None:
    """Name each small-multiple panel, in :func:`small_title_pt` ink."""
    for ax, name in zip(axes, names, strict=False):
        ax.set_title(name, fontsize=small_title_pt(type_), color=plotstyle.INK)


def panel_kernels(drawn: Sequence[Curve], kernels: Sequence[str]) -> list[str]:
    """The kernels that get a panel: ``kernels`` in their order, or every drawable kernel, alphabetical, when none is
    named. A named kernel without a drawable curve is refused."""
    known = sorted({curve.kernel for curve in drawn})
    if missing := [kernel for kernel in kernels if kernel not in known]:
        raise rules.FigureInputError(f"no curve to draw for {', '.join(missing)}; drawable: {', '.join(known)}")
    return list(kernels) or known


def kernel_panels(drawn: Sequence[Curve], kernels: Sequence[str], geomean_panel: bool) -> list[list[Curve]]:
    """The curves of each panel: one kernel's per panel, then, with ``geomean_panel``, all of them."""
    panels = [[curve for curve in drawn if curve.kernel == kernel] for kernel in kernels]
    return [*panels, list(drawn)] if geomean_panel else panels


def small_multiples(
    panels: int, width: float, type_: plotstyle.TypeScale
) -> tuple[matplotlib.figure.Figure, list[list[matplotlib.axes.Axes]]]:
    """A grid of ``panels`` shared-axis panels, :data:`SMALL_MULTIPLE_COLUMNS` across, spare cells hidden."""
    columns = min(SMALL_MULTIPLE_COLUMNS, panels)
    rows = -(-panels // columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(width, canvas_height(type_, rows)), squeeze=False, sharex=True, sharey=True
    )
    for ax in list(axes.flat)[panels:]:
        ax.set_visible(False)
    return fig, [list(row) for row in axes]


def figure_modes(
    curves_: Sequence[Curve],
    quantity: Quantity,
    width: float | None = None,
    band: bool = True,
    type_: plotstyle.TypeScale | None = None,
) -> matplotlib.figure.Figure | None:
    """Weak beside strong, one aggregated line per setup in each, on independent Y axes; None when nothing is
    drawable."""
    width = theme.double_column_width() if width is None else width
    type_ = plotstyle.type_scale("author") if type_ is None else type_
    plotstyle.apply()
    refuse_shared_lines(curves_)
    drawn = {mode: restrict(curves_, mode, common_kernels(curves_, mode)) for mode in MODES}
    present = [mode for mode in MODES if drawn[mode]]
    if not present:
        return None
    fig, axes = plt.subplots(1, len(present), figsize=(width, canvas_height(type_)), squeeze=False)
    ideals = [
        panel_curves(ax, drawn[mode], quantity, rank_axis(drawn[mode]), band, type_)
        for ax, mode in zip(axes[0], present, strict=False)
    ]
    for ax, mode in zip(axes[0], present, strict=False):
        ax.set_xlabel("Ranks $P$ (1 GPU per Rank)", fontsize=type_.label_pt)
        ax.set_ylabel(axis_label(quantity, mode), fontsize=type_.label_pt)
        ax.set_title(mode_label(mode), fontsize=type_.title_pt, color=plotstyle.INK)
    fig.tight_layout()
    curves_drawn = [c for mode in present for c in drawn[mode]]
    place_legend(fig, [ideals[0], *series_handles(curves_drawn, type_.line_width)], list(axes[0]), type_)
    return fig


def figure_efficiency(
    curves_: Sequence[Curve],
    width: float | None = None,
    type_: plotstyle.TypeScale | None = None,
) -> matplotlib.figure.Figure | None:
    """eta(P) against P, weak and strong, with the ideal at 1.0."""
    width = theme.double_column_width() if width is None else width
    type_ = plotstyle.type_scale("author") if type_ is None else type_
    return figure_modes(curves_, Quantity.EFFICIENCY, width=width, type_=type_)


def figure_speedup(
    curves_: Sequence[Curve],
    width: float | None = None,
    type_: plotstyle.TypeScale | None = None,
) -> matplotlib.figure.Figure | None:
    """sigma(P) against P -- work-scaled on the weak panel -- with the ideal y = P line."""
    width = theme.double_column_width() if width is None else width
    type_ = plotstyle.type_scale("author") if type_ is None else type_
    return figure_modes(curves_, Quantity.SPEEDUP, width=width, type_=type_)


def figure_per_kernel(
    curves_: Sequence[Curve],
    mode: str,
    quantity: Quantity = Quantity.EFFICIENCY,
    width: float | None = None,
    type_: plotstyle.TypeScale | None = None,
    kernels: Sequence[str] = (),
    geomean_panel: bool = False,
) -> matplotlib.figure.Figure | None:
    """One small panel per kernel of ``mode``, every model overlaid (NOT restricted to common kernels); None when
    nothing is drawable. ``kernels`` picks and orders the panels; ``geomean_panel`` adds each series' geomean over
    ALL its kernels of ``mode`` with its 95% band."""
    width = theme.double_column_width() if width is None else width
    type_ = plotstyle.type_scale("author") if type_ is None else type_
    plotstyle.apply()
    drawn = [curve for curve in drawable(curves_) if curve.mode == mode]
    if not drawn:
        return None
    refuse_shared_lines(drawn)
    kernels = panel_kernels(drawn, kernels)
    ranks = rank_axis(drawn)
    panels = kernel_panels(drawn, kernels, geomean_panel)
    fig, axes = small_multiples(len(panels), width, type_)
    flat = [ax for row in axes for ax in row][: len(panels)]
    # Only the geomean panel carries a band: one kernel's line is one measurement per P.
    ideals = [
        panel_curves(ax, part, quantity, ranks, i >= len(kernels), type_)
        for i, (ax, part) in enumerate(zip(flat, panels, strict=False))
    ]
    title_panels(
        flat, [panel_title(k, kernels) for k in kernels] + [f"{GEOMEAN_LABEL} (all kernels)"] * geomean_panel, type_
    )
    for ax in axes[-1]:
        ax.set_xlabel("Ranks $P$", fontsize=type_.label_pt)
    for row in axes:
        row[0].set_ylabel(axis_label(quantity, mode), fontsize=type_.label_pt)
    fig.tight_layout()
    place_legend(fig, [ideals[0], *series_handles(drawn, type_.line_width, counted=geomean_panel)], flat, type_)
    return fig


class SummaryRow(NamedTuple):
    """One setup's mark: the geomean over its kernels of each one's geomean eta over the P all of them share, and the P
    of its panel that are not among those."""

    setup: str
    model: str
    mode: str
    interval: summary.Interval
    kernels: int
    missing_ranks: tuple[int, ...]


def summary_rows(curves_: Sequence[Curve]) -> list[SummaryRow]:
    """One :class:`SummaryRow` per (setup, mode) whose kernels share a P."""
    drawn = drawable(curves_)
    grouped: dict[tuple[str, str, str], list[Curve]] = {}
    for curve in drawn:
        grouped.setdefault((curve.setup, curve.model, curve.mode), []).append(curve)
    rows: list[SummaryRow] = []
    for (setup, model, mode), part in sorted(grouped.items()):
        ranks = shared_ranks(part)
        if not ranks:
            continue
        shared = [dataclasses.replace(c, points=tuple(p for p in c.points if p.ranks in ranks)) for c in part]
        interval = summary.geomean_interval([curve.mean_efficiency() for curve in shared])
        panel = rank_axis([curve for curve in drawn if curve.mode == mode])
        rows.append(SummaryRow(setup, model, mode, interval, len(part), tuple(p for p in panel if p not in ranks)))
    return rows


def drawn_ends(interval: summary.Interval) -> tuple[float, float]:
    """``interval``'s ends, or the point twice where the interval was withheld."""
    if math.isfinite(interval.low) and math.isfinite(interval.high):
        return interval.low, interval.high
    return interval.point, interval.point


def summary_mark(
    ax: matplotlib.axes.Axes,
    index: int,
    row: SummaryRow,
    type_: plotstyle.TypeScale,
) -> None:
    """One setup's geomean eta at X ``index`` with its 95% interval, and below it its kernel count and the P of the
    panel it leaves out."""
    interval = row.interval
    # below summary.MIN_INTERVAL_SAMPLES kernels the interval is withheld: a bare point
    low, high = drawn_ends(interval)
    ax.errorbar(
        index,
        interval.point,
        yerr=[[interval.point - low], [high - interval.point]],
        markersize=type_.marker_size * 4.0 / 3.0,
        linestyle="",
        elinewidth=type_.line_width * 0.75,
        capsize=type_.marker_size / 2.0,
        zorder=5,
        **series_style(study_tags.packet_of(row.setup), row.model),
    )
    # BELOW the mark: above it the label lands on the ideal line and on the panel's name.
    # Neighbours alternate between two depths so their labels never share a line.
    ax.annotate(
        f"n={row.kernels}" + (f", no P={','.join(map(str, row.missing_ranks))}" if row.missing_ranks else ""),
        (index, low),
        textcoords="offset points",
        xytext=(0, -2.0 - (index % 2) * (type_.annotation_pt + 1.0)),
        ha="center",
        va="top",
        fontsize=type_.annotation_pt,
        color=plotstyle.MUTED,
    )


def summary_panel(
    ax: matplotlib.axes.Axes,
    part: Sequence[SummaryRow],
    ceiling: float,
    type_: plotstyle.TypeScale,
) -> None:
    """One scaling law's panel of :func:`figure_summary`: a mark per setup, the ideal at 1, Y from 0 to
    ``ceiling`` (shared by both panels)."""
    for index, row in enumerate(part):
        summary_mark(ax, index, row, type_)
    ax.axhline(1.0, color=plotstyle.REFERENCE, linewidth=1.1, linestyle=(0, (4, 3)), zorder=2)
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(part) - 0.4)
    ax.set_ylim(0.0, ceiling)
    plotstyle.value_axis(ax, "y")
    type_axes(ax, type_)
    plotstyle.despine(ax)


def figure_summary(
    curves_: Sequence[Curve],
    width: float | None = None,
    type_: plotstyle.TypeScale | None = None,
) -> matplotlib.figure.Figure | None:
    """Geomean eta per setup with its 95% interval (a point, not a bar), weak beside strong; None when nothing is
    drawable."""
    width = theme.double_column_width() if width is None else width
    type_ = plotstyle.type_scale("author") if type_ is None else type_
    plotstyle.apply()
    refuse_shared_lines(drawable(curves_))
    rows = summary_rows(curves_)
    if not rows:
        return None
    present = modes_in({row.mode for row in rows})
    fig, axes = plt.subplots(1, len(present), figsize=(width, canvas_height(type_)), squeeze=False, sharey=True)
    # Series are named by the shared legend, not by X tick labels.
    handles = [Line2D([], [], color=plotstyle.REFERENCE, linestyle=(0, (4, 3)), label="Ideal (Efficiency = 1)")]
    ceiling = max(1.0, *(drawn_ends(row.interval)[1] for row in rows)) * 1.15
    for ax, mode in zip(axes[0], present, strict=False):
        summary_panel(ax, [row for row in rows if row.mode == mode], ceiling, type_)
        ax.set_title(mode_label(mode), fontsize=type_.title_pt, color=plotstyle.INK)
    axes[0][0].set_ylabel("Geomean $\\eta$ over Kernels", fontsize=type_.label_pt)
    fig.tight_layout()
    keys = series_keys((study_tags.packet_of(row.setup), row.model) for row in rows)
    marks = [
        Line2D([], [], linestyle="", markersize=type_.marker_size, label=series_label(*key), **series_style(*key))
        for key in keys
    ]
    place_legend(fig, handles + marks, list(axes[0]), type_)
    return fig


#: The right-hand panel of :func:`figure_per_kernel`: every series' geomean over its kernels.
GEOMEAN_LABEL: str = "Geomean"


def points_table(curves_: Sequence[Curve]) -> pd.DataFrame:
    """The numbers behind every mark: one row per (setup, kernel, mode, P)."""
    return pd.DataFrame(
        [
            {
                "setup": curve.setup,
                "model": curve.model,
                "kernel": curve.kernel,
                "scaling_mode": curve.mode,
                "ranks": point.ranks,
                "nodes": point.nodes,
                "single_rank_ns": point.single_rank_ns,
                "ranked_ns": point.ranked_ns,
                "work_ratio": point.work_ratio,
                "achieved_speedup": point.achieved_speedup,
                "ideal_speedup": point.ideal_speedup,
                "efficiency": point.efficiency,
                "mean_efficiency": curve.mean_efficiency(),
            }
            for curve in curves_
            for point in curve.points
        ]
    )


def dropped_table(curves_: Sequence[Curve]) -> pd.DataFrame:
    """One row per point the sweep did not measure, per curve too short to draw, and per P a setup's geomean is not
    drawn at (no kernel named)."""
    rows = [
        {"setup": setup, "kernel": kernel, "scaling_mode": mode, "ranks": ranks, "reason": reason}
        for setup, kernel, mode, ranks, reason in dropped_points(curves_)
    ]
    rows += [
        {
            "setup": curve.setup,
            "kernel": curve.kernel,
            "scaling_mode": curve.mode,
            "ranks": -1,
            "reason": f"curve has {len(curve.points)} point(s), fewer than {MIN_CURVE_POINTS}; not drawn",
        }
        for curve in single_point_curves(curves_)
    ]
    rows += [
        {"setup": setup, "kernel": "", "scaling_mode": mode, "ranks": ranks, "reason": hole_reason(missing)}
        for setup, mode, ranks, missing in aggregate_holes(curves_)
    ]
    return pd.DataFrame(rows)


def hole_reason(missing: Sequence[str]) -> str:
    """Why a geomean is not drawn at a P (:func:`aggregate_holes`)."""
    return f"no geomean: {', '.join(missing)} not measured"
