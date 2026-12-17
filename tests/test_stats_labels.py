# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one spelling of every figure word and value: Title Case, three-significant-digit numbers, direction-marked
axes, contrast-safe text and the shared row labels."""

import math

import pytest

from hpcagent_bench.stats import cost, labels, population, style


def test_title_case_is_the_one_implementation() -> None:
    """The style and labels names are the same function; the efficacy facade re-exports it too."""
    assert labels.title_case is style.title_case
    assert labels.title_case("C +lang-skills") == "C + Lang Skills"
    assert labels.title_case("a report of the run") == "A Report of the Run"


@pytest.mark.parametrize(
    ("value", "want"),
    [(1.2345, "1.23×"), (12.345, "12.3×"), (1000.0, "1e+03×")],
)
def test_format_speedup_uses_three_significant_digits(value: float, want: str) -> None:
    assert labels.format_speedup(value) == want


def test_number_labels_refuse_a_non_measurement() -> None:
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="non-finite"):
            labels.plain_number(bad)
    with pytest.raises(ValueError, match="non-finite"):
        labels.format_speedup(math.nan)


def test_cost_and_value_labels() -> None:
    assert labels.format_cost(123_456.0) == "1.23e+05"
    assert labels.value_label(1.2345, kind="speedup") == labels.format_speedup(1.2345)
    assert labels.value_label(1.2345, kind="cost") == labels.format_cost(1.2345)
    assert labels.value_label(1.2345) == labels.plain_number(1.2345)
    with pytest.raises(ValueError, match="unknown value kind"):
        labels.value_label(1.0, kind="ratio")  # pyright: ignore[reportArgumentType]


def test_axis_labels_name_the_direction_and_the_unit() -> None:
    assert labels.speedup_axis_label() == "Speedup (↑)"
    assert labels.speedup_axis_label("numba cpu") == "Speedup over Numba CPU (↑)"
    assert labels.time_axis_label("ms") == "Time (ms) (↓)"
    with pytest.raises(ValueError, match="unit is empty"):
        labels.time_axis_label("  ")


def test_text_color_reaches_the_contrast_floor() -> None:
    assert labels.text_color("#ffffff") == style.INK
    assert labels.text_color("#1c1c1e") == "#ffffff"
    with pytest.raises(ValueError, match="4.5:1"):
        labels.text_color("#777777")
    with pytest.raises(ValueError, match="#RRGGBB"):
        labels.text_color("grey")


def test_panel_title_uses_the_same_title_case() -> None:
    assert labels.panel_title("hip +cpf-tool") == "HIP + CPF Tool"


def test_row_and_cost_labels_are_shared() -> None:
    assert labels.MEASURE_LABELS[labels.Measure.SUCCESS] == "Solved Rate"
    assert labels.speedup_row_label(population.KernelPolicy.SERVED) == labels.SERVED_SPEEDUP_LABEL
    assert labels.cost_row_label("billed") == "Billed Tokens"
    card = cost.resolve("billed")
    assert labels.cost_axis_label(card).startswith("Billed\u00a0Tokens")
