# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Figure input checks: every refusal names the offending value, column, group or identity."""

import math

import pandas as pd
import pytest

from hpcagent_bench import config
from hpcagent_bench.stats import rules


def test_a_missing_column_is_named() -> None:
    with pytest.raises(rules.FigureInputError, match=r"\['tokens'\]"):
        rules.require_columns(pd.DataFrame({"setup": ["a"]}), ["tokens"])


def test_an_unknown_value_is_named_with_its_valid_set() -> None:
    series = pd.Series(["a", "b"])
    assert rules.require_values(series, ["a", "b"], "mode") is series
    with pytest.raises(rules.FigureInputError, match="'c'"):
        rules.require_values(pd.Series(["a", "c"]), ["a", "b"], "mode")


def test_run_counts_must_be_positive_and_equal_within_a_group() -> None:
    frame = pd.DataFrame({"setup": ["a", "a", "b"], "kernel": ["k", "k", "k"], "runs": [20, 20, 20]})
    assert rules.require_run_counts(frame) is frame
    with pytest.raises(rules.FigureInputError, match="non-positive"):
        rules.require_run_counts(frame.assign(runs=[20, 0, 20]))
    with pytest.raises(rules.FigureInputError, match="more than one"):
        rules.require_run_counts(frame.assign(runs=[20, 21, 20]))


def test_repetitions_follow_the_configured_floor() -> None:
    frame = pd.DataFrame({"setup": ["a"], "kernel": ["k"], "runs": [20]})
    assert rules.require_min_repetitions(frame) is frame
    with (
        config.overridden("statistics.min_repetitions", 25),
        pytest.raises(rules.FigureInputError, match="min_repetitions 25"),
    ):
        rules.require_min_repetitions(frame)


def test_non_finite_measurements_are_refused_by_row() -> None:
    series = pd.Series([1.0, math.nan], index=["k1", "k2"])
    with pytest.raises(rules.FigureInputError, match="k2"):
        rules.require_finite(series, "speedup")


def test_identity_mismatch_names_both_sides() -> None:
    rules.require_identity("billed", "billed", "cost card")
    with pytest.raises(rules.FigureInputError, match="'billed'"):
        rules.require_identity("billed", "api-priced", "cost card")
