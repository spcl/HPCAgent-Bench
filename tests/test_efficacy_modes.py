# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The efficacy figure's relative mode, its baseline band, its key and its labels."""

import dataclasses
import math
import pathlib

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.collections import PathCollection, PolyCollection

from hpcagent_bench import config
from hpcagent_bench.stats import labels, summary
from hpcagent_bench.stats.figures import efficacy, marks
from tests import test_plot_score_change as fixtures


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
    (row,) = efficacy.relative_rows(pair(2.0, 4.0, 100e3, 50e3))
    assert row.control.x == row.control.y == 0.0
    assert 2.0**row.treated.x == pytest.approx(2.0)
    assert 2.0**row.treated.y == pytest.approx(0.5)
    assert row.baseline is not None
    assert efficacy.baseline_text(row.baseline, efficacy.Measure.SPEEDUP) == "2.0x"
    assert efficacy.baseline_text(row.baseline, efficacy.Measure.COST) == f"{row.baseline.y / 1e3:.0f}K"


@pytest.mark.parametrize(("tokens", "text"), [(1.15e6, "1.15M"), (820e3, "820K"), (math.nan, "")])
def test_the_band_prints_tokens_in_thousands_or_millions(tokens: float, text: str) -> None:
    point = dataclasses.replace(efficacy.UNCHANGED_POINT, y=tokens)
    assert efficacy.baseline_text(point, efficacy.Measure.COST) == text


@pytest.mark.parametrize("base", [efficacy.DEFAULT_CONFIG, efficacy.PAPER_CONFIG], ids=["author", "print"])
def test_relative_mode_draws_one_mark_per_column_and_the_baseline_band(
    tmp_path: pathlib.Path, base: efficacy.FigureConfig
) -> None:
    """At print size ``style.save`` refuses any text outside the print range, the band's label included."""
    frame = pair(2.0, 4.0, 100e3, 50e3)
    stats = fixtures.plot.points(frame[~frame.skills], frame[frame.skills])
    config = dataclasses.replace(base, mode=marks.Mode.RELATIVE)
    out = efficacy.figure_dot_row([("Blind", "no-score", stats, frame)], tmp_path / "dots.pdf", config=config)
    assert pathlib.Path(out).with_suffix(".pdf").exists()


def test_relative_token_changes_stay_scatter_under_the_violin_default() -> None:
    """The ratio of means is not the location of the differently distributed per-kernel token ratios."""
    frame = fixtures.one_setup_raw(off_tokens=1000.0, on_tokens=500.0)
    (row,) = efficacy.relative_rows(frame)
    series = efficacy.reduce_pair(*efficacy.skill_halves(frame))
    assert series is not None
    assert row.treated.y == pytest.approx(math.log2(series.y))
    assert row.treated.y_samples == ()
    fig, ax = plt.subplots()
    config = dataclasses.replace(efficacy.DEFAULT_CONFIG, mode=marks.Mode.RELATIVE, mark=marks.Mark.VIOLIN)
    efficacy.draw_measure_row(ax, [row], efficacy.Measure.COST, "s", {}, config)
    assert not [collection for collection in ax.collections if isinstance(collection, PolyCollection)]
    offsets = [
        tuple(offset)
        for collection in ax.collections
        if isinstance(collection, PathCollection)
        for offset in collection.get_offsets()
    ]
    assert offsets == [(0.0, row.treated.y), (0.0, row.treated.y)]  # the marker and its white underlay


def test_a_row_of_stub_columns_draws_with_no_key(tmp_path: pathlib.Path) -> None:
    out = efficacy.figure_dot_row([("Stub", "cpf-src", pd.DataFrame(), pd.DataFrame())], tmp_path / "dots.pdf")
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
    assert labels.title_case(text) == titled
    assert efficacy.title_case(text) == titled  # the facade still names the one implementation


def test_a_packet_column_finds_its_language_verdict() -> None:
    """The test table names a column by language; the figure's column also names the packet it delivered."""
    row = efficacy.SetupRow("qwen38", "C +lang-skills", "#000000", efficacy.UNCHANGED_POINT, efficacy.UNCHANGED_POINT)
    assert efficacy.verdicts_of({("qwen38", "C"): (True, False)}, row) == (True, False)
    assert efficacy.verdicts_of({("qwen38", "C +lang-skills"): (False, True)}, row) == (False, True)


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
    flat, got_ncol = efficacy.key_columns(groups, width)
    assert got_ncol == ncol
    assert [handle.get_label() for handle in flat] == labels


def test_two_line_fold_shortens_the_longest_line() -> None:
    assert efficacy.two_line_fold("Solved Rate") == "Solved\nRate"
    assert efficacy.two_line_fold("Speedup") == "Speedup"
    assert max(map(len, efficacy.two_line_fold("Speedup Change").splitlines())) == len("Speedup")
