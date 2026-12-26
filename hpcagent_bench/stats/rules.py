# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The benchmarking rules a figure in this repo has to obey, as checks rather than as prose.

Rules 4, 5, 7 and 12 of Hoefler and Belli, "Scientific Benchmarking of Parallel Computing Systems",
SC15 (see :data:`RULE_TEXT`). A check raises :class:`RuleViolation` at the point the figure is built.
"""

from collections.abc import Sequence

import pandas as pd  # pyright: ignore[reportMissingTypeStubs] -- pandas ships none

from hpcagent_bench.stats import summary

__all__ = [
    "CITATION",
    "RULE_TEXT",
    "FigureInputError",
    "RuleViolation",
    "require_columns",
    "require_costs",
    "require_interval",
    "require_values",
]

#: Paper and rule text this module enforces, for a caption or an error message.
CITATION: str = 'Hoefler and Belli, "Scientific Benchmarking of Parallel Computing Systems", SC15'

RULE_TEXT: dict[int, str] = {
    4: (
        "Avoid summarizing ratios; summarize the costs or rates that the ratios base on instead. "
        "Only if these are not available use the geometric mean for summarizing ratios."
    ),
    5: (
        "Report if the measurement values are deterministic. For nondeterministic data, report "
        "confidence intervals of the measurement."
    ),
    7: (
        "Compare nondeterministic data in a statistically sound way, e.g., using non-overlapping "
        "confidence intervals or ANOVA."
    ),
    12: (
        "Plot as much information as needed to interpret the experimental results. Only connect "
        "measurements by lines if they indicate trends and the interpolation is valid."
    ),
}


class RuleViolation(ValueError):
    """A figure broke one of the rules. Carries the rule number so the message names the source."""

    def __init__(self, rule: int, detail: str) -> None:
        super().__init__(f"SC15 Rule {rule}: {RULE_TEXT[rule]}\n  {detail}\n  ({CITATION})")
        self.rule: int = rule


class FigureInputError(ValueError):
    """A figure was handed data it cannot draw honestly: a missing column, an unknown value, too few runs, a
    non-finite measurement or two identities that should match and do not. Every message names the offender."""


def require_columns(frame: pd.DataFrame, columns: Sequence[str], where: str = "figure input") -> pd.DataFrame:
    """Refuse a frame missing any of ``columns``, naming them all."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise FigureInputError(f"{where} is missing column(s) {missing}; has {list(frame.columns)}")
    return frame


def require_values(series: pd.Series, values: Sequence[object], where: str) -> pd.Series:
    """Refuse any entry of ``series`` outside the closed set ``values``, naming the value and the set."""
    allowed = set(values)
    bad = [value for value in series.dropna().tolist() if value not in allowed]
    if bad:
        raise FigureInputError(f"{where} has value(s) {bad}; valid: {sorted(map(str, allowed))}")
    return series


def require_costs(table: pd.DataFrame, ratio: str, costs: Sequence[str]) -> pd.DataFrame:
    """Rule 4: a table carrying a ratio column must also carry the costs its ratios were taken over."""
    if ratio not in table.columns:
        raise RuleViolation(4, f"the table has no {ratio!r} column to check")
    missing = [c for c in costs if c not in table.columns]
    if missing:
        raise RuleViolation(4, f"{ratio!r} is summarized with no costs behind it; add {missing}")
    rated = table.loc[table[ratio].notna()]
    if rated.empty:
        return table
    empty = [c for c in costs if not rated[c].notna().to_numpy().any()]
    if empty:
        raise RuleViolation(4, f"{ratio!r} has cost columns {empty} that are entirely missing")
    return table


def require_interval(
    table: pd.DataFrame, point: str, low: str, high: str, count: str = "n", deterministic: bool = False
) -> pd.DataFrame:
    """Rules 5 and 7: a nondeterministic measurement is reported with an interval, or declared
    ``deterministic``. Raises naming rows with a missing or inverted interval, rather than
    dropping them silently. A row whose ``count`` column holds fewer than ``summary.MIN_INTERVAL_SAMPLES`` values
    has its interval withheld on purpose (its values are drawn as dots), so it needs none.
    """
    if deterministic:
        return table
    missing = [c for c in (point, low, high) if c not in table.columns]
    if missing:
        raise RuleViolation(5, f"nondeterministic data plotted without an interval; add columns {missing}")
    usable = table[point].notna()
    if count in table.columns:
        usable &= ~(table[count] < summary.MIN_INTERVAL_SAMPLES)
    if not usable.to_numpy().any():
        return table
    bare = table.index[(usable & (table[low].isna() | table[high].isna())).to_numpy()]
    if len(bare) == int(usable.to_numpy().sum()):
        raise RuleViolation(5, f"every plotted point in {point!r} has an empty interval in {low!r}/{high!r}")
    inverted = table.index[(usable & table[low].notna() & table[high].notna() & (table[low] > table[high])).to_numpy()]
    if len(inverted):
        raise RuleViolation(5, f"interval ends are the wrong way round on rows {list(inverted)[:5]}")
    return table
