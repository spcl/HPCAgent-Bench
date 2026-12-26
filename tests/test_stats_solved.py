# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Solved-only cells: a failure is never a slow success."""

import math

import pytest

from hpcagent_bench.stats import rules, solved


def cell(
    solved_count: int = 2, speedups: tuple[float, ...] = (2.0, 3.0), costs: tuple[float, ...] = (100.0, 200.0)
) -> solved.SolvedCell:
    return solved.SolvedCell("a", "k", 5, solved_count, speedups, costs)


def test_a_cell_counts_only_its_solved_runs() -> None:
    item = cell()
    assert item.rate == pytest.approx(0.4)
    assert item.mean_cost == pytest.approx(150.0)
    assert solved.solved_only([item, cell(0, (), ())]) == (item,)


def test_a_cell_refuses_impossible_counts_or_measurements() -> None:
    with pytest.raises(rules.FigureInputError, match="solved 6 of runs 5"):
        solved.SolvedCell("a", "k", 5, 6)
    with pytest.raises(rules.FigureInputError, match="speedups"):
        cell(3, (2.0, 3.0))
    with pytest.raises(rules.FigureInputError, match="non-finite"):
        cell(2, (math.nan, 3.0))


def test_a_run_of_unknown_outcome_bounds_the_rate() -> None:
    """Two of five solved and one unknown: between 40% and 60%."""
    item = solved.SolvedCell("a", "k", 5, 2, (2.0, 3.0), unknown=1)
    assert (item.rate, item.highest_rate) == pytest.approx((0.4, 0.6))
    with pytest.raises(rules.FigureInputError, match="unknown 4 of runs 5"):
        solved.SolvedCell("a", "k", 5, 2, unknown=4)
