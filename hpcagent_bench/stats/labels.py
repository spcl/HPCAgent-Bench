# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The words a figure writes: one Title Case rule, the number formats, and the row
labels shared by the efficacy and kernel-runs figures.

Nothing here reads a font file or a data frame: it is pure text, so a panel name and a value label have one
spelling across every builder.
"""

import enum
import math
from typing import Literal

from hpcagent_bench.stats import cost as cost_models
from hpcagent_bench.stats import population, style

__all__ = [
    "MEASURES",
    "MEASURE_LABELS",
    "SERVED_SPEEDUP_LABEL",
    "Measure",
    "cost_axis_label",
    "cost_card_name",
    "cost_row_label",
    "format_cost",
    "format_speedup",
    "panel_title",
    "plain_number",
    "speedup_row_label",
    "title_case",
    "value_label",
]

#: The one Title Case implementation lives in :mod:`hpcagent_bench.stats.style`; this is its public name.
title_case = style.title_case


def plain_number(value: float) -> str:
    """``value`` to three significant digits. A non-finite number is a missing measurement, not text to print."""
    if not math.isfinite(value):
        raise ValueError(f"cannot label non-finite number {value!r}")
    return f"{value:.3g}"


def format_speedup(value: float) -> str:
    """A speed-up value label, three significant digits followed by ``×``."""
    return f"{plain_number(value)}×"


def format_cost(value: float) -> str:
    """A token-cost value label, three significant digits (the unit belongs in the axis label)."""
    return plain_number(value)


def panel_title(text: str) -> str:
    """A panel name in the one Title Case spelling."""
    return title_case(text)


def value_label(value: float, kind: Literal["speedup", "cost", "plain"] = "plain") -> str:
    """The printed form of a value the caption quotes; ``kind`` picks the unit, not the number of digits."""
    match kind:
        case "speedup":
            return format_speedup(value)
        case "cost":
            return format_cost(value)
        case "plain":
            return plain_number(value)
        case _:
            raise ValueError(f"unknown value kind {kind!r}; known: speedup, cost, plain")


class Measure(enum.Enum):
    """One stacked row of a dot-row figure: what each setup REACHED over the experiment baseline
    (``SPEEDUP``), how many of its kernels it got RIGHT (``SUCCESS``), and what it SPENT (``COST``)."""

    SPEEDUP = enum.auto()
    SUCCESS = enum.auto()
    COST = enum.auto()


#: The measures a dot-row figure stacks, top to bottom.
MEASURES: tuple[Measure, ...] = tuple(Measure)

#: Each measure's default axis label.
MEASURE_LABELS: dict[Measure, str] = {
    Measure.SPEEDUP: "Speedup",
    Measure.SUCCESS: "Solved Rate",
    Measure.COST: "Token Cost",
}

#: The speedup row's label when failures enter at 1x instead of being left out.
SERVED_SPEEDUP_LABEL: str = "Speedup (1x Fallback)"


def speedup_row_label(over: population.KernelPolicy) -> str:
    """The speedup row's Y label under ``over``."""
    return SERVED_SPEEDUP_LABEL if over == population.KernelPolicy.SERVED else MEASURE_LABELS[Measure.SPEEDUP]


def cost_card_name(name: str) -> str:
    """A cost card's KEY as a label word: ``billed`` -> ``Billed``."""
    return str(name).replace("-", " ").replace("_", " ").title()


def cost_row_label(name: str) -> str:
    """The one-line token-cost Y title of a dot row (``billed`` -> ``Billed Tokens``); weights go to the caption."""
    card = cost_card_name(name)
    return f"{card} Tokens" if card else "Tokens"


def cost_axis_label(card: cost_models.CostModel) -> str:
    """The token-cost Y title of a panel figure: the card's name over its (fresh input, cached input, output)
    weights; no-break spaces keep each line whole when the axis folds a tall label."""
    weights = f"({card.fresh_input:g}, {card.cached_input:g}, {card.output:g})"
    return f"{cost_row_label(card.key)}\n{weights}".replace(" ", "\N{NO-BREAK SPACE}")
