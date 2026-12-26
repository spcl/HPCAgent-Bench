# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Consumers of the kernel speedups figure: the exclusion rules, the pairing rule, and the tables."""

import dataclasses
import json
import logging
import math
import pathlib

import pandas as pd
import pytest
from PIL import Image

from hpcagent_bench.stats import canon, palette, rules, setup_names, style, summary, theme
from hpcagent_bench.stats.figures import kernel_speedups, per_kernel


def row(framework: str, kernel: str, ms: str, status: str = "ok", validated: int | None = 1) -> dict[str, object]:
    return {
        "framework": framework,
        "preset": "XL",
        "datatype": "float64",
        "kernel": kernel,
        "impl": "dace",
        "status": status,
        "validated": validated,
        "median_ms": ms,
        "failure": "",
        "error": "",
    }


def test_a_ratio_table_with_no_costs_is_refused() -> None:
    """The rule is a check, not a comment: a ratio with no costs behind it has to fail loudly."""
    with pytest.raises(rules.RuleViolation, match="Rule 4"):
        rules.require_costs(pd.DataFrame({"speedup": [1.4]}), "speedup", ("numerator_ms",))


# Per-kernel figure: two DaCe canon-sweep columns beside every model's CPF setup of a synthetic llr40 experiment, all
# against numba.

CANON_COLUMNS: tuple[str, ...] = ("dace_cpu", "dace_cpu_canon")
CPF_CONDITIONS: tuple[str, ...] = ("cpf-tool", "cpf-src")


def kernel_rows(
    canon_frame: pd.DataFrame,
    observations: pd.DataFrame | None,
    tag: tuple[str, ...],
    canon_columns: tuple[str, ...] = CANON_COLUMNS,
    mark_pending: bool = False,
) -> list[kernel_speedups.Row]:
    """The figure's rows as the CLI builds them for the llr40 CPF setups."""
    pattern = setup_names.setup_pattern("llr40")
    return kernel_speedups.kernel_rows(
        canon_frame, observations, tag, canon_columns, pattern, CPF_CONDITIONS, mark_pending=mark_pending
    )


def kernel_comparison(
    canon_frame: pd.DataFrame, observations: pd.DataFrame, tag: tuple[str, ...], out: pathlib.Path
) -> pathlib.Path:
    return kernel_speedups.kernel_comparison(
        canon_frame, observations, tag, out, CANON_COLUMNS, setup_names.setup_pattern("llr40"), CPF_CONDITIONS
    )


TAG40: tuple[str, ...] = ("k1", "k2", "k3")

#: A tag wide enough for the token geomean's interval (summary.MIN_INTERVAL_SAMPLES kernels): a tokens table over fewer
#: has no interval on any row and is refused under Rule 5.
TAG_TOKENS: tuple[str, ...] = ("k1", "k2", "k3", "k4", "k5", "k6")


def canon_table(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """A ``canon`` table frame: (column, kernel, median_ms), always validated."""
    return pd.DataFrame(
        [{"run": "r1", "column": column, "kernel": kernel, "median_ms": ms, "validated": 1}
         for column, kernel, ms in rows]
    )  # fmt: skip


def episode_row(setup: str, kernel: str, speedup: float, run_suffix: str = "1") -> dict[str, object]:
    """One ``row_kind=submission`` episode row: what ``population_answers.kernel_answers`` and
    ``population_answers.graded_episode_rows`` both need."""
    return {
        "run_root": f"j{run_suffix}",
        "job": f"j{run_suffix}",
        "episode_id": f"{setup}-{kernel}-{run_suffix}",
        "setup": setup,
        "row_kind": "submission",
        "kernel": kernel,
        "speedup": speedup,
        "baseline_ns": 1.0e6,  # 1 ms, in nanoseconds -- ANSWER_COLUMNS' own unit
        "native_ns": 1.0e6 / speedup,
        "baseline": "numba",
        "timing_suspect": 0,
        "ts_ms": int(run_suffix),
        "attempt_index": 1,
        "timing_reduction": "mw4x5",
        "denominator": "best-of(numba,c)",
    }


def token_row(setup: str, kernel: str, tokens: float, run_suffix: str = "1") -> dict[str, object]:
    """One ``row_kind=episode`` row: what ``population_answers.kernel_tokens`` reads a spend off (spec T4)."""
    return {
        "run_root": f"j{run_suffix}", "job": f"j{run_suffix}", "episode_id": f"{setup}-{kernel}-{run_suffix}",
        "setup": setup, "row_kind": "episode", "kernel": kernel, "tokens": tokens, "ts_ms": int(run_suffix),
    }  # fmt: skip


@pytest.fixture(name="llr40_canon")
def llr40_canon_fixture() -> pd.DataFrame:
    """dace_cpu and dace_cpu_canon against numba: k1 and k2 validated on every column, k3 validated on numba alone (a
    compiler that never timed it) -- TAG40 names all three."""
    return canon_table(
        [
            ("numba", "k1", 100.0), ("numba", "k2", 200.0), ("numba", "k3", 100.0),
            ("dace_cpu", "k1", 50.0), ("dace_cpu", "k2", 100.0),
            ("dace_cpu_canon", "k1", 10.0), ("dace_cpu_canon", "k2", 20.0),
        ]
    )  # fmt: skip


@pytest.fixture(name="llr40_observations")
def llr40_observations_fixture() -> pd.DataFrame:
    """Two models, each with a ``cpf-tool`` and a ``cpf-src`` setup, complete over TAG_TOKENS (and so over TAG40);
    qwen38's cpf-src setup runs k1 twice (a repeat, for the per-kernel interval), everything else once."""
    rows: list[dict[str, object]] = []
    for model in ("qwen38", "oss120b"):
        for condition, suffix, speedups in (
            ("cpf-tool", "c-cpf-tool", {"k1": 2.0, "k2": 3.0, "k3": 1.5, "k4": 1.2, "k5": 4.0, "k6": 1.4}),
            ("cpf-src", "c-cpf-src", {"k1": 2.5, "k2": 3.5, "k3": 1.8, "k4": 1.1, "k5": 5.0, "k6": 1.6}),
        ):
            setup = f"llr40-{model}-{suffix}"
            for index, (kernel, speedup) in enumerate(speedups.items()):
                rows.append(episode_row(setup, kernel, speedup))
                rows.append(token_row(setup, kernel, 1000.0 + 100.0 * index))
            if model == "qwen38" and condition == "cpf-src":
                # A second, slightly different episode of k1: the per-kernel interval this row's ratios_low/ratios_high
                # bound is over THESE repeats, not over the kernel axis.
                rows.append(episode_row(setup, "k1", 2.7, run_suffix="2"))
                rows.append(token_row(setup, "k1", 1200.0, run_suffix="2"))
    return pd.DataFrame(rows)


def test_canon_row_matches_the_ratio_and_scopes_to_the_tag(llr40_canon: pd.DataFrame) -> None:
    row = kernel_speedups.canon_kernel_row(llr40_canon, "dace_cpu_canon", TAG40)
    assert row.ratios == {"k1": pytest.approx(10.0), "k2": pytest.approx(10.0), "k3": 1.0}
    assert row.numerator_ms["k1"] == pytest.approx(100.0)
    assert row.numerator_ms["k2"] == pytest.approx(200.0)
    assert row.denominator_ms["k1"] == pytest.approx(10.0)
    assert row.denominator_ms["k2"] == pytest.approx(20.0)
    # k3 is FILLED at 1x, not dropped (rule): numba timed it, dace_cpu_canon never did, and that "no result" is flagged
    # rather than made to look like a real measurement.
    assert row.ratios["k3"] == 1.0
    assert math.isnan(row.denominator_ms["k3"])
    assert row.delivered == {"k1": True, "k2": True, "k3": False}
    assert row.color == palette.framework_color("dace_cpu_canon")
    assert row.marker == palette.marker("cpf")
    assert row.label == "DaCe+CPF"
    # No repetition and no agent: nothing to bound, nothing spent.
    assert row.ratios_low == {}
    assert row.ratios_high == {}
    assert row.tokens == {}


def test_canon_row_ignores_kernels_outside_the_tag(llr40_canon: pd.DataFrame) -> None:
    """Regression: a canon sweep commonly spans more kernels than one figure's tag. A row that is not scoped to the
    tag would let the summary geomean a population the panel never drew."""
    row = kernel_speedups.canon_kernel_row(llr40_canon, "dace_cpu", ("k1",))
    assert set(row.ratios) == {"k1"}


def test_a_best_of_denominator_races_gcc_and_numba_per_kernel() -> None:
    """The figure says "Best of GCC and Numba", so a compiler column divides the faster of the two."""
    frame = canon_table(
        [
            ("cc_autopar", "k1", 2911.0),
            ("numba", "k1", 0.50),
            ("numba_fastmath", "k1", 0.55),
            ("cc_autopar", "k2", 10.0),
            ("numba", "k2", 40.0),
            ("numba_fastmath", "k2", 5.0),
        ]
    )
    row = kernel_speedups.canon_kernel_row(frame, "numba_fastmath", ("k1", "k2"), baseline="best-of(numba,c)")
    assert row.ratios == pytest.approx({"k1": 0.50 / 0.55, "k2": 10.0 / 5.0})
    assert row.numerator_ms == pytest.approx({"k1": 0.50, "k2": 10.0})


def test_a_canon_table_with_two_validated_sweeps_of_a_column_is_refused(llr40_canon: pd.DataFrame) -> None:
    """One canon.db accumulates sweeps, read_times keeps one time per (column, kernel): the row refuses to pick by
    row order. A stale unvalidated row of the other sweep is no mix."""
    both = pd.concat([llr40_canon, llr40_canon.assign(run="r2")], ignore_index=True)
    with pytest.raises(ValueError, match="more than once"):
        kernel_speedups.canon_kernel_row(both, "dace_cpu_canon", TAG40)
    resync = pd.concat([llr40_canon, llr40_canon.assign(run="r2", validated=0)], ignore_index=True)
    assert kernel_speedups.canon_kernel_row(resync, "dace_cpu_canon", TAG40).ratios["k1"] == pytest.approx(10.0)


def test_two_setups_of_one_model_share_colour_and_differ_in_shape(llr40_observations: pd.DataFrame) -> None:
    """Channel rule of every model x packet figure: COLOUR is the model, SHAPE is the packet."""
    cpf_tool = kernel_speedups.agent_kernel_row(
        llr40_observations, "llr40-qwen38-c-cpf-tool", "qwen38", "cpf-tool", TAG40
    )
    cpf_src = kernel_speedups.agent_kernel_row(llr40_observations, "llr40-qwen38-c-cpf-src", "qwen38", "cpf-src", TAG40)
    assert cpf_tool.color == cpf_src.color == palette.model_color("qwen38")
    assert (cpf_tool.marker, cpf_src.marker) == (palette.packet_marker("cpf-tool"), palette.packet_marker("cpf-src"))
    assert cpf_tool.marker != cpf_src.marker
    # Two models under one condition share the shape and differ in colour.
    oss = kernel_speedups.agent_kernel_row(llr40_observations, "llr40-oss120b-c-cpf-src", "oss120b", "cpf-src", TAG40)
    assert cpf_src.marker == oss.marker == palette.packet_marker("cpf-src")
    assert (cpf_src.color, oss.color) == (palette.model_color("qwen38"), palette.model_color("oss120b"))
    assert cpf_src.filled and oss.filled


def test_the_no_packet_control_is_hollow_in_its_models_colour(llr40_observations: pd.DataFrame) -> None:
    # the fixture's rows under the control's condition ("" = no packet)
    control = kernel_speedups.agent_kernel_row(llr40_observations, "llr40-qwen38-c-cpf-src", "qwen38", "", TAG40)
    assert (control.marker, control.filled, control.color) == (
        palette.CONTROL_MARKER,
        False,
        palette.model_color("qwen38"),
    )


def test_agent_row_carries_rule4_costs_and_a_repeat_interval(llr40_observations: pd.DataFrame) -> None:
    row = kernel_speedups.agent_kernel_row(llr40_observations, "llr40-qwen38-c-cpf-src", "qwen38", "cpf-src", TAG40)
    assert row.ratios["k1"] > 0.0
    assert row.numerator_ms["k1"] == pytest.approx(1.0)
    # k1 ran twice (2.5x and 2.7x) and k2 once: under summary.MIN_INTERVAL_SAMPLES runs the interval is withheld (the
    # runs are drawn as dots) rather than fabricated.
    assert math.isnan(row.ratios_low["k1"]) and math.isnan(row.ratios_high["k1"])
    assert math.isnan(row.ratios_low["k2"]) and math.isnan(row.ratios_high["k2"])
    assert row.tokens["k1"] == pytest.approx(1200.0)  # "latest" run's own task total, not k1's first


def test_the_summary_slot_leaves_out_a_compilers_1x_placeholders(llr40_canon: pd.DataFrame) -> None:
    """dace_cpu_canon never timed k3, which is drawn crossed at 1x; entering that 1x would make the summary partly a
    statement about coverage (solved kernels only)."""
    rows = kernel_rows(llr40_canon, None, TAG40)
    fig = kernel_speedups.kernel_figure(rows, TAG40)
    printed = [text.get_text() for text in fig.axes[0].texts if text.get_gid() == style.CLEAR_GID]
    assert style.ratio_label(10.0) in printed, printed
    assert style.ratio_label(100.0 ** (1.0 / 3.0)) not in printed, printed


def test_rows_keep_only_tag_complete_conditions(llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame) -> None:
    rows = kernel_rows(llr40_canon, llr40_observations, TAG40)
    setups = {row.framework for row in rows}
    assert setups == {
        "dace_cpu", "dace_cpu_canon",
        "llr40-qwen38-c-cpf-tool", "llr40-qwen38-c-cpf-src",
        "llr40-oss120b-c-cpf-tool", "llr40-oss120b-c-cpf-src",
    }  # fmt: skip


def test_adding_compiler_columns_does_not_change_any_agent_rows_ratios(
    llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame
) -> None:
    """Wiring Pluto/ppcg_hip into the figure (``--canon-columns``) only ADDS rows -- it must never change an agent
    setup's own per-kernel speedup (its S_i)."""
    columns_2 = CANON_COLUMNS
    columns_4 = (*columns_2, "pluto", "ppcg_hip")
    before = {row.framework: row.ratios for row in kernel_rows(llr40_canon, llr40_observations, TAG40, columns_2)}
    after = {row.framework: row.ratios for row in kernel_rows(llr40_canon, llr40_observations, TAG40, columns_4)}
    agent_setups = [key for key in before if key not in columns_2]
    assert agent_setups  # the fixture must actually carry agent rows, or this test proves nothing
    for setup in agent_setups:
        assert after[setup] == before[setup], setup
    assert "pluto" not in before
    assert "ppcg_hip" not in before
    assert "pluto" in after
    assert "ppcg_hip" in after
    rows_4 = kernel_rows(llr40_canon, llr40_observations, TAG40, columns_4)
    pluto_row = next(row for row in rows_4 if row.framework == "pluto")
    assert pluto_row.ratios == dict.fromkeys(TAG40, 1.0)  # no validated pluto row anywhere -> every kernel 1x
    assert pluto_row.delivered == dict.fromkeys(TAG40, False)


def test_the_per_kernel_figure_renders_with_missing_marks_and_rule_checked_tables(
    llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame, tmp_path: pathlib.Path
) -> None:
    out = tmp_path / "llr40"
    stem = kernel_comparison(llr40_canon, llr40_observations, TAG_TOKENS, out)
    assert stem.with_suffix(".pdf").is_file()
    assert stem.with_suffix(".png").is_file()
    kernels = pd.read_csv(tmp_path / "llr40-kernels.csv")
    # dace_cpu never timed k3 (test_canon_row_matches_the_ratio_and_scopes_to_the_tag): the emitted table carries it at
    # 1x rather than dropping the row (rule).
    dace_k3 = kernels[(kernels.framework == "dace_cpu") & (kernels.kernel == "k3")]
    assert len(dace_k3) == 1
    assert dace_k3["speedup"].iloc[0] == pytest.approx(1.0)
    rows = pd.read_csv(tmp_path / "llr40-summary.csv")
    assert (rows["n"] > 0).all()
    # Under summary.MIN_INTERVAL_SAMPLES kernels a row's interval is withheld (blank); other rows bracket the point.
    bounded = rows[rows["n"] >= summary.MIN_INTERVAL_SAMPLES]
    assert bounded["geomean_low"].notna().all()
    assert (bounded["geomean_low"] <= bounded["geomean"]).all()
    assert (bounded["geomean"] <= bounded["geomean_high"]).all()
    assert rows[rows["n"] < summary.MIN_INTERVAL_SAMPLES]["geomean_low"].isna().all()
    token_summary = pd.read_csv(tmp_path / "llr40-tokens-summary.csv")
    # The two canon columns spend no tokens and must be ABSENT, never a zero row.
    assert set(token_summary["framework"]).isdisjoint(CANON_COLUMNS)


def test_the_tokens_table_is_the_token_slots_geomean(
    llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame
) -> None:
    """Paper rule: the token summary is the geomean over the served kernels -- the value and interval the figure's
    token slot draws."""
    rows = kernel_rows(llr40_canon, llr40_observations, TAG_TOKENS)
    frame = kernel_speedups.token_summary_table(rows).set_index("framework")
    tokens = kernel_speedups.kernel_metrics(rows, TAG_TOKENS)[1]
    for row, one in zip(rows, tokens.series, strict=True):
        if not row.tokens:
            continue
        point, low, high = per_kernel.summary_geomean(one.cells)
        got = frame.loc[row.framework]
        assert (got.gm_tokens, got.gm_tokens_low, got.gm_tokens_high) == pytest.approx((point, low, high))
        assert got.gm_tokens == pytest.approx(summary.geomean(list(row.tokens.values())))


def test_a_tokens_table_too_thin_for_any_interval_withholds_every_interval(
    llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame
) -> None:
    """Three kernels are under ``summary.MIN_INTERVAL_SAMPLES``: every row's interval is withheld (blank, its kernels
    drawn as dots) and its n says why, so Rule 5 accepts the table rather than a fabricated interval."""
    rows = kernel_rows(llr40_canon, llr40_observations, TAG40)
    table = kernel_speedups.token_summary_table(rows)
    assert not table.empty
    assert (table["n"] < summary.MIN_INTERVAL_SAMPLES).all()
    assert table["gm_tokens_low"].isna().all() and table["gm_tokens_high"].isna().all()


def test_the_summary_table_leaves_out_a_compilers_placeholders(llr40_canon: pd.DataFrame) -> None:
    """dace_cpu_canon solved k1 and k2 (10x each) and never timed k3 (1x, crossed): the summary row is the slot's
    number, 10x over n=2, not 4.6x over three."""
    (row,) = kernel_rows(llr40_canon, None, TAG40, ("dace_cpu_canon",))
    summary_row = kernel_speedups.summary_table([row]).iloc[0]
    assert summary_row["n"] == 2
    assert summary_row["geomean"] == pytest.approx(10.0)
    assert set(kernel_speedups.table([row])["kernel"]) == set(TAG40)  # the placeholder is still a kernel row


# The user's four corrections to the rendered figure: log2 geometry read back as ratios, a visible summary whisker, an
# omitted tokens panel with nothing to draw, and a legend that clears the rotated kernel labels and says what it is
# showing.


def test_log2_change_is_signed_at_one_and_nan_off_a_placeholder() -> None:
    from hpcagent_bench.stats.summary import log2_change

    assert log2_change(1.0) == pytest.approx(0.0)
    assert log2_change(2.0) == pytest.approx(1.0)
    assert log2_change(0.5) == pytest.approx(-1.0)
    # A 75x outlier sits at a SMALL log2 distance, not at 74 the way signed_change would place it.
    assert log2_change(75.0) < 7.0
    assert math.isnan(log2_change(0.0))
    assert math.isnan(log2_change(-1.0))


def test_the_speedup_panel_is_log2_geometry_read_back_in_ratios(llr40_canon: pd.DataFrame) -> None:
    """Every doubling the same distance apart (a linear signed change put one 75x outlier 74 units from zero and
    swamped every other mark), and the ticks still read as speedups: the "2x" tick sits at the ratio 2 on a base-2
    log axis."""
    fig = kernel_speedups.kernel_figure(kernel_rows(llr40_canon, None, TAG40), TAG40)
    ax = fig.axes[0]
    labels = [tick.get_text() for tick in ax.get_yticklabels()]
    positions = list(ax.get_yticks())
    scale, base = ax.get_yscale(), ax.yaxis.get_transform().base
    assert (scale, base) == ("log", 2.0)
    assert "1x" in labels
    assert "2x" in labels
    assert "4x" in labels
    assert positions[labels.index("2x")] == pytest.approx(2.0)


def test_the_1x_line_wears_the_baselines_own_colour(llr40_canon: pd.DataFrame) -> None:
    """The 1x line IS the baseline (numba), so it is drawn in numba's colour, not a neutral rule."""
    fig = kernel_speedups.kernel_figure(kernel_rows(llr40_canon, None, TAG40), TAG40)
    colours = [line.get_color() for line in fig.axes[0].get_lines() if list(line.get_ydata()) == [1.0, 1.0]]
    assert colours == [palette.framework_color(kernel_speedups.BASELINE)], colours


@pytest.mark.parametrize(
    ("with_tokens", "axes", "ylabel"),
    [(False, 1, "Speedup over Numba"), (True, 2, "Billed Tokens")],
    ids=["no_tokens", "tokens"],
)
def test_figure_omits_the_tokens_panel_when_no_row_spends_tokens(
    llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame, with_tokens: bool, axes: int, ylabel: str
) -> None:
    rows = kernel_rows(llr40_canon, llr40_observations if with_tokens else None, TAG40)
    fig = kernel_speedups.kernel_figure(rows, TAG40, "title")
    assert len(fig.axes) == axes
    assert fig.axes[-1].get_ylabel() == ylabel


def test_legend_names_each_optimizer_and_the_cross_only_when_one_is_drawn(llr40_canon: pd.DataFrame) -> None:
    """The legend keys what a reader cannot read off the axes: which shape is which optimizer, and the cross when a
    kernel carries one. The interval method is the caption's."""
    rows = kernel_rows(llr40_canon, None, TAG40)
    labels = [
        handle.get_label()
        for handle in kernel_speedups.legend_handles(rows, kernel_speedups.kernel_metrics(rows, TAG40))
    ]
    assert labels == ["DaCe+AOpt", "DaCe+CPF", style.NOT_DELIVERED_LABEL]
    complete = kernel_rows(llr40_canon, None, ("k1",))
    handles = kernel_speedups.legend_handles(complete, kernel_speedups.kernel_metrics(complete, ("k1",)))
    assert [handle.get_label() for handle in handles] == ["DaCe+AOpt", "DaCe+CPF"]


def test_figure_prints_at_text_width_and_names_its_summary_statistic(llr40_canon: pd.DataFrame) -> None:
    """Drawn at the size the page prints it: a figure* is text width, and a single speedup panel is a short strip,
    not a page."""
    rows = kernel_rows(llr40_canon, None, TAG40)
    fig = kernel_speedups.kernel_figure(rows, TAG40)
    width, height = (float(v) for v in fig.get_size_inches())
    labels = [label.get_text() for label in fig.axes[0].get_yticklabels()]
    kernel_ticks = [label.get_text() for label in fig.axes[0].get_xticklabels()]
    tick_length = fig.axes[0].xaxis.get_major_ticks()[0].tick1line.get_markersize()
    annotations = [text.get_text() for text in fig.axes[0].texts]
    assert width == pytest.approx(theme.double_column_width())
    assert height < 2.6
    assert "1x" in labels
    assert fig.axes[0].get_ylabel() == "Speedup over Numba"
    assert len(kernel_ticks) == len(TAG40) + 1
    assert kernel_ticks[-1] == "Geomean"
    assert "Geomean" not in annotations
    assert tick_length > 0.0
    assert fig.texts == []  # no title unless one is asked for


def test_summary_column_prints_each_geomean_value(llr40_canon: pd.DataFrame) -> None:
    rows = kernel_rows(llr40_canon, None, TAG40)
    fig = kernel_speedups.kernel_figure(rows, TAG40)
    texts = [text.get_text() for text in fig.axes[0].texts]
    # The spelling is the shared speller's, not restated here: the property is that every row's geomean is printed.
    (speed,) = kernel_speedups.kernel_metrics(rows, TAG40)
    expected = [style.ratio_label(per_kernel.summary_geomean(one.cells)[0]) for one in speed.series]
    assert all(value in texts for value in expected), (expected, texts)


def test_the_figure_is_saved_at_the_configured_dpi_not_a_figure_exception(
    llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame, tmp_path: pathlib.Path
) -> None:
    """The 150-dpi exception is gone: kernel_speedups goes through the one style.save contract."""
    from hpcagent_bench import config

    out = tmp_path / "llr40_dpi"
    with config.overridden("plotting.output.dpi", 100.0):
        kernel_comparison(llr40_canon, llr40_observations, TAG_TOKENS, out)
    with Image.open(out.with_suffix(".png")) as image:
        assert image.info["dpi"][0] == pytest.approx(100.0, abs=1.0)


@pytest.fixture(name="pending_canon")
def pending_canon_fixture() -> pd.DataFrame:
    """numba times k1-k3; the CPF column validates k1, runs k2 and fails it, and has no row for k3."""
    frame = canon_table([("numba", "k1", 100.0), ("numba", "k2", 100.0), ("numba", "k3", 100.0),
                         ("dace_cpu_canon", "k1", 10.0), ("dace_cpu_canon", "k2", 50.0)])  # fmt: skip
    frame.loc[(frame["column"] == "dace_cpu_canon") & (frame["kernel"] == "k2"), "validated"] = 0
    return frame


def test_mark_pending_splits_a_kernel_never_attempted_from_one_that_failed(pending_canon: pd.DataFrame) -> None:
    """k2 ran and failed: it keeps its cross at 1x, a kernel row, and -- solved kernels only -- no place in the
    summary. k3 has no row yet: it leaves the ratios and the geomean and is named pending."""
    row = kernel_speedups.canon_kernel_row(pending_canon, "dace_cpu_canon", TAG40, mark_pending=True)
    assert row.ratios == {"k1": pytest.approx(10.0), "k2": 1.0}
    assert row.delivered == {"k1": True, "k2": False}
    assert row.pending == frozenset({"k3"})
    assert row.excluded == "1 pending"
    summary_row = kernel_speedups.summary_table([row]).iloc[0]
    assert summary_row["n"] == 1
    assert summary_row["excluded"] == "1 pending"
    assert summary_row["geomean"] == pytest.approx(10.0)
    assert set(kernel_speedups.table([row])["kernel"]) == {"k1", "k2"}
    # A kernel the baseline never ran is pending too.
    frame = pending_canon[~((pending_canon["column"] == "numba") & (pending_canon["kernel"] == "k1"))]
    no_baseline = kernel_speedups.canon_kernel_row(frame, "dace_cpu_canon", TAG40, mark_pending=True)
    assert no_baseline.pending == frozenset({"k1", "k3"})


def test_a_failed_kernel_draws_at_one_and_enters_no_summary(pending_canon: pd.DataFrame) -> None:
    """The 1x placeholder is a drawing convention, not a measurement: k2 failed, so it draws in its kernel slot and
    stays out of the geomean, which would otherwise credit the failure with parity and pull a 10x row down to
    3.2x."""
    row = kernel_speedups.canon_kernel_row(pending_canon, "dace_cpu_canon", TAG40)
    assert row.ratios == {"k1": pytest.approx(10.0), "k2": 1.0, "k3": 1.0}
    summary_row = kernel_speedups.summary_table([row]).iloc[0]
    assert summary_row["n"] == 1
    assert summary_row["geomean"] == pytest.approx(10.0)
    assert summary_row["wins"] == 1
    assert summary_row["losses"] == 0


def test_mark_pending_keeps_a_setup_not_yet_served_every_kernel(
    llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame
) -> None:
    partial = llr40_observations[
        ~((llr40_observations["setup"] == "llr40-oss120b-c-cpf-tool") & (llr40_observations["kernel"] == "k3"))
    ]
    setup = "llr40-oss120b-c-cpf-tool"
    assert setup not in {row.framework for row in kernel_rows(llr40_canon, partial, TAG40)}
    rows = {row.framework: row for row in kernel_rows(llr40_canon, partial, TAG40, mark_pending=True)}
    assert rows[setup].pending == frozenset({"k3"})
    assert set(rows[setup].ratios) == {"k1", "k2"}
    assert rows["llr40-qwen38-c-cpf-tool"].pending == frozenset()


def test_an_incomplete_setup_is_dropped_by_name_or_kept_with_its_coverage_in_the_key(
    llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    """``--include-incomplete`` keeps the setup with the missing kernel pending; without it the drop is logged. A row
    whose tokens cover fewer kernels than it served says so in its key entry."""
    setup, frame = "llr40-oss120b-c-cpf-tool", llr40_observations
    partial = frame[~((frame["setup"] == setup) & (frame["kernel"] == "k3"))]
    pattern = setup_names.setup_pattern("llr40")
    with caplog.at_level(logging.WARNING, logger=kernel_speedups.LOG.name):
        kernel_speedups.kernel_rows(llr40_canon, partial, TAG40, (), pattern)
    assert f"dropping {setup} (2/3 tag kernels); --include-incomplete keeps it" in caplog.text
    kept = kernel_speedups.kernel_rows(llr40_canon, partial, TAG40, (), pattern, include_incomplete=True)
    row = next(row for row in kept if row.framework == setup)
    assert row.pending == frozenset({"k3"})
    assert kernel_speedups.token_coverage(row, TAG40) == ""
    untotalled = dataclasses.replace(row, tokens={"k1": row.tokens["k1"]})
    assert kernel_speedups.token_coverage(untotalled, TAG40) == " (Tokens: 1 of 2 Kernels)"
    # No total yet for any kernel: the row has no token mark at all, so the key must say so.
    assert kernel_speedups.token_coverage(dataclasses.replace(row, tokens={}), TAG40) == " (Tokens: 0 of 2 Kernels)"
    # A canon column spends no tokens: nothing is missing.
    assert kernel_speedups.token_coverage(dataclasses.replace(row, tokens={}, spends_tokens=False), TAG40) == ""


def test_the_legend_keys_pending_apart_from_the_cross(pending_canon: pd.DataFrame) -> None:
    """A pending-only kernel adds the pending entry and not the cross; a failure adds the cross."""
    only_pending = kernel_speedups.canon_kernel_row(pending_canon, "dace_cpu_canon", ("k1", "k3"), mark_pending=True)
    metrics = kernel_speedups.kernel_metrics([only_pending], ("k1", "k3"))
    labels = [handle.get_label() for handle in kernel_speedups.legend_handles([only_pending], metrics)]
    assert labels == ["DaCe+CPF", style.PENDING_LABEL]
    both = kernel_speedups.canon_kernel_row(pending_canon, "dace_cpu_canon", TAG40, mark_pending=True)
    metrics = kernel_speedups.kernel_metrics([both], TAG40)
    labels = [handle.get_label() for handle in kernel_speedups.legend_handles([both], metrics)]
    assert labels == ["DaCe+CPF", style.NOT_DELIVERED_LABEL, style.PENDING_LABEL]


def test_the_figure_draws_one_pending_mark_per_pending_kernel(pending_canon: pd.DataFrame) -> None:
    row = kernel_speedups.canon_kernel_row(pending_canon, "dace_cpu_canon", TAG40, mark_pending=True)
    fig = kernel_speedups.kernel_figure([row], TAG40)
    assert sum(c.get_gid() == style.PENDING_GID for c in fig.axes[0].collections) == 1


def test_a_kernel_numba_did_not_verify_is_timed_against_the_fallback() -> None:
    """Where Numba fails, C autopar is the baseline; the row says how many kernels took it."""
    frame = canon_table([("numba", "k1", 100.0), ("cc_autopar", "k1", 80.0), ("cc_autopar", "k2", 40.0),
                         ("dace_cpu_canon", "k1", 10.0), ("dace_cpu_canon", "k2", 10.0)])  # fmt: skip
    row = kernel_speedups.canon_kernel_row(frame, "dace_cpu_canon", ("k1", "k2"), baseline_fallback="cc_autopar")
    assert row.ratios == {"k1": pytest.approx(10.0), "k2": pytest.approx(4.0)}
    assert row.numerator_ms["k2"] == pytest.approx(40.0)
    assert row.excluded == "1 over cc_autopar"
    unfilled = kernel_speedups.canon_kernel_row(frame, "dace_cpu_canon", ("k1", "k2"))
    # solved without a baseline time: no ratio, and no 1x placeholder that calls it unsolved
    assert set(unfilled.ratios) == set(unfilled.delivered) == {"k1"}
    assert unfilled.no_baseline == frozenset({"k2"})


def test_the_fallback_never_replaces_a_numba_time() -> None:
    times = {"numba": {"k1": 100.0}, "cc_autopar": {"k1": 5.0, "k2": 7.0}}
    merged, filled = canon.with_fallback(times, "numba", "cc_autopar")
    assert merged["numba"] == {"k1": 100.0, "k2": 7.0}
    assert filled == frozenset({"k2"})
    assert canon.with_fallback(times, "numba", "") == (times, frozenset())


@pytest.mark.parametrize(
    ("baseline", "label", "ink"),
    [
        pytest.param("numba", "Speedup over Numba", False, id="one-framework"),
        pytest.param("best-of(numba,c)", "Speedup over Best of GCC and Numba", True, id="best-of"),
    ],
)
def test_the_reference_line_names_every_reference_a_best_of_denominator_races(
    baseline: str, label: str, ink: bool
) -> None:
    assert kernel_speedups.baseline_label(baseline) == label
    assert (kernel_speedups.baseline_color(baseline) == style.INK) is ink


# An agent row keeps a kernel it ran but never solved out of its data and summary (no ratio is defined over it).


def test_an_agent_row_notes_the_unsolved_runs_it_omits(
    llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame
) -> None:
    """oss120b's cpf-tool setup ran k3 and never solved it: the row keeps k3 out of its ratios (no ratio is defined)
    and out of its summary, and its note says so with the count."""
    drop = (
        (llr40_observations["setup"] == "llr40-oss120b-c-cpf-tool")
        & (llr40_observations["kernel"] == "k3")
        & (llr40_observations["row_kind"] == "submission")
    )
    partial = llr40_observations.loc[~drop]
    row = kernel_speedups.agent_kernel_row(partial, "llr40-oss120b-c-cpf-tool", "oss120b", "cpf-tool", TAG40)
    assert set(row.ratios) == {"k1", "k2"}  # k3 keeps its episode rows, so it is served, not pending
    assert row.excluded == kernel_speedups.unsolved_note(1)
    summary_row = kernel_speedups.summary_table([row]).iloc[0]
    assert summary_row["n"] == 2
    assert summary_row["excluded"] == "unsolved runs omitted (N=1)"


def test_the_caption_keeps_pending_and_unsolved_apart(
    llr40_canon: pd.DataFrame, llr40_observations: pd.DataFrame
) -> None:
    """A kernel never attempted is pending; a kernel run and failed is unsolved. One note, two disjoint counts, each
    with its own number."""
    frame = llr40_observations
    dropped = (frame["setup"] == "llr40-oss120b-c-cpf-tool") & (
        ((frame["kernel"] == "k3") & (frame["row_kind"] == "submission")) | (frame["kernel"] == "k6")
    )
    partial = frame.loc[~dropped]
    rows = {row.framework: row for row in kernel_rows(llr40_canon, partial, TAG_TOKENS, mark_pending=True)}
    row = rows["llr40-oss120b-c-cpf-tool"]
    assert row.pending == frozenset({"k6"})
    assert set(row.ratios) == {"k1", "k2", "k4", "k5"}
    assert row.excluded == "1 pending; unsolved runs omitted (N=1)"


def test_a_complete_row_stays_quiet_about_unsolved(llr40_observations: pd.DataFrame) -> None:
    """Every fixture setup solves every kernel it ran: no note, exactly as before the count existed."""
    row = kernel_speedups.agent_kernel_row(llr40_observations, "llr40-qwen38-c-cpf-src", "qwen38", "cpf-src", TAG40)
    assert row.excluded == "none"


def test_a_kernel_without_a_baseline_time_is_named_and_not_crossed_as_unsolved() -> None:
    """Pluto solved k2 and numba did not: k2 has no ratio, and the key and the note say why. Only k3, which Pluto itself
    failed, gets the cross and a row with ``solved`` False."""
    frame = canon_table(
        [("numba", "k1", 100.0), ("numba", "k3", 100.0), ("pluto", "k1", 50.0), ("pluto", "k2", 50.0)]
    )  # fmt: skip
    row = kernel_speedups.canon_kernel_row(frame, "pluto", TAG40)
    assert row.ratios == {"k1": pytest.approx(2.0), "k3": 1.0}
    assert row.excluded == "no baseline time for k2"
    table = kernel_speedups.table([row]).set_index("kernel")
    assert table["solved"].to_dict() == {"k1": True, "k3": False}
    metrics = kernel_speedups.kernel_metrics([row], TAG40)
    assert [cell.kernel for cell in metrics[0].cells] == ["k1", "k3"]
    keyed = [handle.get_label() for handle in kernel_speedups.legend_handles([row], metrics)]
    assert keyed == ["Pluto", "No Baseline Time (No Mark): k2", style.NOT_DELIVERED_LABEL]


# A kernel's interval is one of the ratio drawn beside it.


def timed_runs(ratio: float) -> str:
    """One input's five runs a side, native 100 to 140 and the baseline ``ratio`` times that, as a final grade keeps
    them."""
    native = [100.0, 110.0, 120.0, 130.0, 140.0]
    return json.dumps([[native, [ratio * run for run in native]]])


def slot_row(slot: int, speedup: float, episode: str = "", ts: int = 100, kernel: str = "k1") -> dict[str, object]:
    """Slot ``slot``'s credited answer of ``speedup`` on ``kernel``, its timed runs kept."""
    return {
        **episode_row("llr40-qwen38-c", kernel, speedup),
        "episode_id": episode or f"s{slot}",
        "slot": slot,
        "ts_ms": ts,
        "grade_cell_reps": timed_runs(speedup),
    }


def agent_row(rows: list[dict[str, object]], tag: tuple[str, ...] = ("k1",)) -> kernel_speedups.Row:
    return kernel_speedups.agent_kernel_row(pd.DataFrame(rows), "llr40-qwen38-c", "qwen38", "", tag)


def test_the_timed_runs_of_one_slot_never_bound_the_median_of_two() -> None:
    """Slots at 2x and 8x draw 5x. The 2x slot's runs gave an interval around 2; two slots carry none."""
    alone = agent_row([slot_row(1, 2.0)])
    assert alone.ratios["k1"] == pytest.approx(2.0)
    assert alone.ratios_low["k1"] < 2.0 < alone.ratios_high["k1"]
    both = agent_row([slot_row(1, 2.0), slot_row(2, 8.0)])
    assert both.ratios["k1"] == pytest.approx(5.0)
    assert math.isnan(both.ratios_low["k1"]) and math.isnan(both.ratios_high["k1"])
    assert both.replicates == {}


def test_the_interval_of_seven_slots_holds_their_median() -> None:
    """Four slots at 1x and three at 10x: the median 1 is drawn, and the geomean's interval was [1.39, 7.20]."""
    row = agent_row([slot_row(slot, speedup) for slot, speedup in enumerate((1.0,) * 4 + (10.0,) * 3, start=1)])
    assert row.ratios["k1"] == pytest.approx(1.0)
    assert (row.ratios_low["k1"], row.ratios_high["k1"]) == pytest.approx((1.0, 10.0))


def test_a_superseded_run_of_a_slot_is_not_in_the_interval() -> None:
    """Six slots from 2.0x to 2.05x, each run once before at 20x: the first runs entered the interval, [3.58, 11.30]."""
    now = [slot_row(slot, 2.0 + 0.01 * (slot - 1)) for slot in range(1, 7)]
    before = [slot_row(slot, 20.0, episode=f"old{slot}", ts=1) for slot in range(1, 7)]
    row = agent_row(before + now)
    assert row.ratios["k1"] == pytest.approx(2.025)
    assert 2.0 <= row.ratios_low["k1"] <= 2.025 <= row.ratios_high["k1"] <= 2.05


def test_the_summary_table_states_the_interval_the_summary_slot_draws() -> None:
    """Six kernels at 2x whose runs scatter: the slot draws the runs' noise, the table said [2, 2]."""
    rows = [slot_row(1, 2.0, episode=kernel, kernel=kernel) for kernel in TAG_TOKENS]
    row = agent_row(rows, TAG_TOKENS)
    drawn = per_kernel.summary_geomean(kernel_speedups.kernel_metrics([row], TAG_TOKENS)[0].cells)
    table = kernel_speedups.summary_table([row]).iloc[0]
    assert (table["geomean"], table["geomean_low"], table["geomean_high"]) == pytest.approx(drawn)
    assert drawn[1] < 1.95 and drawn[2] > 2.05


def test_a_run_infrastructure_ended_for_good_is_noted_apart_from_the_unsolved_ones() -> None:
    """k1 is solved, the agent gave up on k2, and an outage took k3's last attempt: one unsolved and one unknown."""
    rows = [slot_row(1, 2.0, episode="k1"), {**token_row("llr40-qwen38-c", "k1", 10.0), "episode_id": "k1"}]
    rows += [
        {**token_row("llr40-qwen38-c", kernel, 10.0), "slot": 1, "episode_cause": cause}
        for kernel, cause in (("k2", "agent"), ("k3", "relaunch_limit"))
    ]
    assert agent_row(rows, TAG40).excluded == "unsolved runs omitted (N=1); runs of unknown outcome omitted (N=1)"
