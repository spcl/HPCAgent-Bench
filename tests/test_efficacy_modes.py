# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The efficacy figure's relative mode, its baseline band, its key and its labels."""

import dataclasses
import math
import pathlib
import types

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from hpcagent_bench import config
from hpcagent_bench.stats import distribution, labels, rules, summary
from hpcagent_bench.stats.figures import efficacy
from hpcagent_bench.stats.figures.efficacy import draw as _efficacy_draw
from hpcagent_bench.stats.figures.efficacy import layout as _efficacy_layout
from hpcagent_bench.stats.figures.efficacy import reduce as _efficacy_reduce
from tests import test_plot_score_change as fixtures

# The facade is deliberately narrow; these tests reach into the three layers it is built from.
efficacy_figures = types.SimpleNamespace(
    **{**vars(_efficacy_reduce), **vars(_efficacy_layout), **vars(_efficacy_draw)}
)


@pytest.fixture(autouse=True)
def unrecorded_limits_are_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    """These observations record no episode limits, so they are read as a database from before the limits were
    recorded is: ``budgets.matched_limits`` flag (strict refuses unrecorded limits)."""
    config.set_override("budgets.matched_limits", "flag")


def test_a_cost_change_is_a_ratio_of_arithmetic_means() -> None:
    """SC15: costs summarize with the arithmetic mean, so a cost change is mean(treated) / mean(control), not the
    mean of the per-kernel ratios (which here would be (0.5 + 2.0) / 2 = 1.25)."""
    interval = summary.mean_ratio_ci([50.0, 400.0, 150.0] * 2, [100.0, 200.0, 300.0] * 2)
    assert interval.point == pytest.approx(600.0 / 600.0)
    assert interval.low <= interval.point <= interval.high


def pair(control_speedup: float, treated_speedup: float, control_tokens: float, treated_tokens: float) -> pd.DataFrame:
    control = fixtures.observation_rows(fixtures.BLIND_PAIR[1], control_speedup, control_tokens, kernels=5)
    treated = fixtures.observation_rows(fixtures.BLIND_PAIR[0], treated_speedup, treated_tokens, kernels=5)
    return fixtures.plot.pair_frame(pd.DataFrame(control + treated), [fixtures.BLIND_PAIR], "no-score-tool")


def test_relative_rows_put_the_control_at_one_and_keep_its_absolute_level() -> None:
    (row,) = efficacy_figures.relative_rows(pair(2.0, 4.0, 100e3, 50e3))
    assert row.control.x == row.control.y == 0.0
    assert 2.0**row.treated.x == pytest.approx(2.0)
    assert 2.0**row.treated.y == pytest.approx(0.5)
    assert row.baseline is not None
    assert efficacy_figures.baseline_text(row.baseline, efficacy_figures.Measure.SPEEDUP) == "2.0x"
    assert efficacy_figures.baseline_text(row.baseline, efficacy_figures.Measure.COST) == f"{row.baseline.y / 1e3:.0f}K"


@pytest.mark.parametrize(("tokens", "text"), [(1.15e6, "1.15M"), (820e3, "820K"), (math.nan, "")])
def test_the_band_prints_tokens_in_thousands_or_millions(tokens: float, text: str) -> None:
    point = dataclasses.replace(efficacy_figures.UNCHANGED_POINT, y=tokens)
    assert efficacy_figures.baseline_text(point, efficacy_figures.Measure.COST) == text


@pytest.mark.parametrize("base", [efficacy_figures.DEFAULT_CONFIG, efficacy_figures.PAPER_CONFIG], ids=["author", "print"])
def test_relative_mode_draws_one_mark_per_column_and_the_baseline_band(
    tmp_path: pathlib.Path, base: efficacy_figures.FigureConfig
) -> None:
    """At print size ``style.save`` refuses any text outside the print range, the band's label included."""
    frame = pair(2.0, 4.0, 100e3, 50e3)
    stats = fixtures.plot.points(frame[~frame.skills], frame[frame.skills])
    config = dataclasses.replace(base, comparison=distribution.ComparisonMode.RELATIVE)
    out = efficacy_figures.figure_dot_row([("Blind", "no-score", stats, frame)], tmp_path / "dots.pdf", config=config)
    assert pathlib.Path(out).with_suffix(".pdf").exists()


def test_a_relative_cost_change_has_no_per_kernel_samples_to_draw() -> None:
    """A relative token cost is a ratio of arithmetic means, not a location for per-kernel token ratios."""
    frame = fixtures.one_setup_raw(off_tokens=1000.0, on_tokens=500.0)
    (row,) = efficacy_figures.relative_rows(frame)
    series = efficacy_figures.reduce_pair(*efficacy_figures.skill_halves(frame))
    assert series is not None
    assert row.treated.y == pytest.approx(math.log2(series.y))
    assert row.treated.y_samples == ()


def test_a_relative_cost_under_a_violin_body_is_refused() -> None:
    """No silent rewrite to scatter: a violin over per-kernel token ratios would misstate a ratio of means."""
    frame = fixtures.one_setup_raw(off_tokens=1000.0, on_tokens=500.0)
    (row,) = efficacy_figures.relative_rows(frame)
    row = dataclasses.replace(row, treated=dataclasses.replace(row.treated, y_samples=(1.0, 2.0, 3.0)))
    unused_fig, ax = plt.subplots()
    config = dataclasses.replace(
        efficacy_figures.DEFAULT_CONFIG, comparison=distribution.ComparisonMode.RELATIVE,
        body=distribution.Body.VIOLIN,
    )
    with pytest.raises(rules.FigureInputError, match="relative token cost"):
        efficacy_figures.draw_measure_row(ax, [row], efficacy_figures.Measure.COST, "s", {}, config)


def test_a_row_of_stub_columns_draws_with_no_key(tmp_path: pathlib.Path) -> None:
    out = efficacy_figures.figure_dot_row([("Stub", "cpf-src", pd.DataFrame(), pd.DataFrame())], tmp_path / "dots.pdf")
    assert pathlib.Path(out).with_suffix(".pdf").exists()


@pytest.mark.parametrize(
    ("text", "titled"),
    [
        ("C +lang-skills", "C + Lang Skills"),
        ("HIP +cpf-tool", "HIP + CPF Tool"),
        ("no-score", "No Score"),
        ("Qwen3.8-27B", "Qwen3.8-27B"),
        ("Baseline (Scored) = 1x", "Baseline (Scored) = 1x"),
        ("DaCe+CPF", "DaCe+CPF"),
    ],
)
def test_title_case_keeps_acronyms_names_and_units(text: str, titled: str) -> None:
    """There is one ``title_case``, in :mod:`labels`; the figure no longer carries a second one."""
    assert labels.title_case(text) == titled


def test_a_verdict_is_looked_up_at_its_exact_canonical_key() -> None:
    """A table naming another column is not this row's verdict: no `` +``-suffix guessing."""
    row = efficacy_figures.SetupRow(
        "qwen38", "C +lang-skills", "#000000", efficacy_figures.UNCHANGED_POINT, efficacy_figures.UNCHANGED_POINT
    )
    assert efficacy_figures.verdicts_of({("qwen38", "C +lang-skills"): (False, True)}, row) == (False, True)
    assert efficacy_figures.verdicts_of({("qwen38", "C"): (True, False)}, row) == (False, False)


@pytest.mark.parametrize(
    ("sizes", "width", "ncol", "labels"),
    [
        pytest.param(
            (3, 2, 2),
            4,
            3,
            ["g0-0", "g0-1", "g0-2", "g1-0", "g1-1", " ", "g2-0", "g2-1", " "],
            id="three_groups_wrap",
        ),
        pytest.param((1, 1, 1), 5, 3, ["g0-0", "g1-0", "g2-0"], id="fits_one_row"),
    ],
)
def test_the_key_columns_pad_and_count_per_group(
    sizes: tuple[int, ...], width: int, ncol: int, labels: list[str]
) -> None:
    groups = [[fixtures.plt.Line2D([], [], label=f"g{g}-{i}") for i in range(size)] for g, size in enumerate(sizes)]
    flat, got_ncol = efficacy_figures.key_columns(groups, width)
    assert got_ncol == ncol
    assert [handle.get_label() for handle in flat] == labels


def test_two_line_fold_shortens_the_longest_line() -> None:
    assert efficacy_figures.two_line_fold("Solved Rate") == "Solved\nRate"
    assert efficacy_figures.two_line_fold("Speedup") == "Speedup"
    assert max(map(len, efficacy_figures.two_line_fold("Speedup Change").splitlines())) == len("Speedup")
