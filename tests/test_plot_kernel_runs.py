# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The kernel-runs figure: solved-only speed-up bodies, a shared rate row and a numbers strip, one group per
condition."""

import pathlib
import subprocess
import sys

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import FillBetweenPolyCollection, LineCollection

from hpcagent_bench import paths
from hpcagent_bench.stats import labels, population_answers, style, theme
from hpcagent_bench.stats.distribution import Body
from hpcagent_bench.stats.figures import kernel_runs
from tests import repeat_runs_stub as stub

#: The figure's command, as a user runs it.
PLOT: tuple[str, ...] = ("-m", "hpcagent_bench.stats.plot", "kernel-runs")
SUFFIXES: tuple[str, ...] = ("-t0", "", "-t1.5")


def stub_observations() -> pd.DataFrame:
    """The repeat stub served at three temperatures, every episode row costing ``10_000 * slot`` tokens."""
    copies: list[pd.DataFrame] = []
    for index, suffix in enumerate(SUFFIXES):
        frame = stub.stub_observations(seed=index)
        setup = frame["setup"].str.replace("fxrepeat", "fxtemp") + suffix
        episode = frame["episode_id"].str.replace(r"^[^.]+", "", regex=True)
        tokens = (10_000 * frame["slot"]).where(frame["row_kind"] == "episode")
        copies.append(
            frame.assign(
                setup=setup,
                episode_id=setup + episode,
                job=frame["job"] + 10 * index,
                tokens=tokens,
                tokens_fresh_input=tokens,
                tokens_cached_input=0.0,
                tokens_output=0.0,
            )
        )
    return pd.concat(copies, ignore_index=True)


def costed_runs(frame: pd.DataFrame) -> pd.DataFrame:
    return kernel_runs.run_costs(frame, population_answers.designed_runs(frame))


def strip_texts(fig: mpl.figure.Figure) -> list[str]:
    """Every label in the numbers strip below the last row."""
    return [text.get_text() for text in fig.axes[-1].texts]


@pytest.mark.parametrize(
    ("setup", "want"),
    [
        pytest.param("fxtemp-qwen38-c-t1.5", 1.5, id="fraction"),
        pytest.param("fxtemp-qwen38-c-t0", 0.0, id="zero"),
        pytest.param("fxtemp-qwen38-c", kernel_runs.DEFAULT_TEMPERATURE, id="served-default"),
    ],
)
def test_the_temperature_is_read_off_the_setup_suffix(setup: str, want: float) -> None:
    assert kernel_runs.temperature_of(setup) == want


def test_three_rows_share_one_column_per_temperature_and_kernel_with_rules_between_groups() -> None:
    fig = kernel_runs.kernel_runs_figure(costed_runs(stub_observations()), list(stub.KERNELS), allow_owed=True)
    assert len(fig.axes) == 3
    columns = len(SUFFIXES) * len(stub.KERNELS)
    assert len(fig.axes[-1].get_xticks()) == columns
    # The rate row carries only the between-group rules (no unity line), so it counts them exactly.
    rules = [line for line in fig.axes[1].get_lines() if line.get_linestyle() == "--"]
    assert len(rules) == len(SUFFIXES) - 1
    groups = [text.get_text() for text in fig.axes[0].texts]
    assert groups == ["Temperature = 0", "Temperature = 1 (Default)", "Temperature = 1.5"]
    violins = [c for c in fig.axes[0].collections if isinstance(c, FillBetweenPolyCollection)]
    assert violins, "the speed-up row is a solved-only violin per cell"


@pytest.mark.parametrize("repeated", [False, True], ids=["two-conditions", "a-condition-spelled-twice"])
def test_two_temperatures_make_a_square_one_column_figure_with_short_group_titles(repeated: bool) -> None:
    """A condition spelled twice in ``--conditions`` (a stray repeat) is one group, not an empty twin."""
    if repeated:
        fig = kernel_runs.kernel_runs_figure(
            costed_runs(stub_observations()), list(stub.KERNELS), allow_owed=True,
            conditions=kernel_runs.parse_conditions("t0,default,t0"),
        )  # fmt: skip
    else:
        frame = kernel_runs.select_conditions(stub_observations(), kernel_runs.parse_conditions("t0,default"))
        fig = kernel_runs.kernel_runs_figure(costed_runs(frame), list(stub.KERNELS), allow_owed=True)
        width, height = fig.get_size_inches()
        assert width == pytest.approx(theme.single_column_width())
        assert height == pytest.approx(width)
    assert [text.get_text() for text in fig.axes[0].texts] == ["T = 0", "T = 1 (Default)"]
    assert len(fig.axes[-1].get_xticks()) == 2 * len(stub.KERNELS)


def test_the_rate_row_prints_solved_shares_and_the_strip_the_counts() -> None:
    fig = kernel_runs.kernel_runs_figure(costed_runs(stub_observations()), list(stub.KERNELS), allow_owed=True)
    rates = [text.get_text() for text in fig.axes[1].texts]
    assert rates and all(text.endswith("%") for text in rates)
    counts = [text for text in strip_texts(fig) if "/" in text]
    want = sorted(
        f"{stub.SOLVED[cell]}/{stub.RUNS - plan.owed}" for cell, plan in stub.PLAN.items() for unused in SUFFIXES
    )
    assert sorted(counts) == want


def test_the_speedup_row_is_a_solved_only_violin_with_a_log_t_interval_marker() -> None:
    fig = kernel_runs.kernel_runs_figure(costed_runs(stub_observations()), list(stub.KERNELS), allow_owed=True)
    ax = fig.axes[0]
    bodies = [c for c in ax.collections if isinstance(c, FillBetweenPolyCollection)]
    assert bodies, "a solved cell draws a violin"
    intervals = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert intervals, "the geomean's log-t interval is drawn over each violin"
    # An unsolved run is absent: no cross is drawn at 1x for it.
    styled = mpl.markers.MarkerStyle("x")
    cross = styled.get_path().transformed(styled.get_transform()).vertices
    crosses = [c for c in ax.collections if c.get_paths() and np.array_equal(c.get_paths()[0].vertices, cross)]
    assert not crosses


def test_the_numbers_strip_names_count_cost_and_spread_with_explicit_nan() -> None:
    fig = kernel_runs.kernel_runs_figure(costed_runs(stub_observations()), list(stub.KERNELS), allow_owed=True)
    texts = strip_texts(fig)
    assert any("/" in text for text in texts), "solved/graded count"
    assert any(text.replace(".", "", 1).isdigit() for text in texts), "mean cost C^w"
    # The three numbers are three separate point-offset rows below the axis.
    assert len([text for text in texts if "/" in text]) == len(stub.SETUPS) * len(stub.KERNELS) * len(SUFFIXES)


def test_a_cell_with_too_few_solved_runs_prints_its_spread_as_nan() -> None:
    import matplotlib.pyplot as plt

    from hpcagent_bench.stats.figures.per_kernel import KernelCell, Run, Series

    one = Series("m", (KernelCell("k", (), runs=(Run(0, 2.0, population_answers.RunState.SOLVED),)),), "#000000")
    ax = plt.subplots()[1]
    kernel_runs.numbers_strip(ax, [one], {"k": 0}, [], style.type_scale("kernel_runs"))
    texts = [text.get_text() for text in ax.texts]
    assert "1/1" in texts
    assert "NaN" in texts, "one solved run has no σ_ln; the cell says so instead of leaving a hole"


def test_measures_and_annotations_are_knobs_not_hard_codes() -> None:
    runs = costed_runs(stub_observations())
    fig = kernel_runs.kernel_runs_figure(
        runs, list(stub.KERNELS), allow_owed=True,
        measures=(labels.Measure.SPEEDUP, labels.Measure.COST), annotations=[(0.0, "note")],
        mark=Body.BOX,
    )  # fmt: skip
    assert len(fig.axes) == 2
    assert "Note" in strip_texts(fig), "an extra below-axis row is titled in the one Title Case spelling"
    assert not [c for c in fig.axes[0].collections if isinstance(c, FillBetweenPolyCollection)], "boxes, not violins"


def test_the_speedup_interval_is_a_log_t_interval_of_the_solved_runs() -> None:
    interval = kernel_runs.log_t_interval([2.0, 4.0, 8.0, 16.0, 32.0], confidence=0.95)
    assert interval.method == "log-t"
    assert interval.point == pytest.approx((2.0 * 4.0 * 8.0 * 16.0 * 32.0) ** 0.2)
    assert interval.low < interval.point < interval.high
    short = kernel_runs.log_t_interval([2.0])
    assert np.isnan(short.low) and np.isnan(short.high), "an interval is withheld below two samples"


def test_a_log_t_interval_refuses_non_positive_values() -> None:
    with pytest.raises(ValueError):
        kernel_runs.log_t_interval([1.0, -2.0])


def test_the_script_writes_the_figure_and_the_runs_behind_it(tmp_path: pathlib.Path) -> None:
    observations = tmp_path / "stub.csv"
    stub_observations().to_csv(observations, index=False)
    out = tmp_path / "temperature.pdf"
    command = [
        sys.executable, *PLOT, str(observations), "--tag", "fxrepeat", "--allow-owed",
        "--out", str(out),
    ]  # fmt: skip
    subprocess.run(command, check=True, capture_output=True, cwd=paths.ROOT)
    for name in ("temperature.pdf", "temperature.png", "temperature.csv"):
        assert (tmp_path / name).is_file(), name
    table = pd.read_csv(tmp_path / "temperature.csv", keep_default_na=False)
    assert sorted(table["condition"].unique()) == ["", "t0", "t1.5"]
    assert len(table) == len(SUFFIXES) * len(stub.SETUPS) * len(stub.KERNELS) * stub.RUNS
    assert set(table[population_answers.RUN_STATE_COLUMN]) <= set(population_answers.RunState.texts())


@pytest.mark.parametrize(
    ("setup", "want"),
    [
        pytest.param("fxtemp-qwen38-c-t1.5", "t1.5", id="temperature"),
        pytest.param("fxtemp-qwen38-c", "", id="default"),
        pytest.param("fx40-qwen38-c-cpf-cpu", "cpf-cpu", id="packet"),
    ],
)
def test_the_condition_is_read_off_the_setup_name(setup: str, want: str) -> None:
    assert kernel_runs.condition_of(setup) == want


def test_one_condition_draws_one_unruled_untitled_group() -> None:
    frame = kernel_runs.select_conditions(stub_observations(), ("",))
    fig = kernel_runs.kernel_runs_figure(costed_runs(frame), list(stub.KERNELS), allow_owed=True)
    assert len(fig.axes[-1].get_xticks()) == len(stub.KERNELS)
    assert not [line for line in fig.axes[1].get_lines() if line.get_linestyle() == "--"]
    assert not fig.axes[0].texts


def test_the_script_refuses_owed_runs_by_default(tmp_path: pathlib.Path) -> None:
    observations = tmp_path / "stub.csv"
    stub_observations().to_csv(observations, index=False)
    command = [sys.executable, *PLOT, str(observations), "--out", str(tmp_path / "runs.pdf")]
    done = subprocess.run(command, check=False, capture_output=True, text=True, cwd=paths.ROOT)
    assert done.returncode != 0
    assert "owed runs" in done.stderr
    assert not (tmp_path / "runs.pdf").exists()
