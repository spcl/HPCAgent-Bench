# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Figure input checks: every refusal names the offending value or column."""

import pandas as pd
import pytest

from hpcagent_bench.stats import rules


def test_a_missing_column_is_named() -> None:
    with pytest.raises(rules.FigureInputError, match=r"\['tokens'\]"):
        rules.require_columns(pd.DataFrame({"setup": ["a"]}), ["tokens"])


def test_an_unknown_value_is_named_with_its_valid_set() -> None:
    series = pd.Series(["a", "b"])
    assert rules.require_values(series, ["a", "b"], "mode") is series
    with pytest.raises(rules.FigureInputError, match="'c'"):
        rules.require_values(pd.Series(["a", "c"]), ["a", "b"], "mode")
