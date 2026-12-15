# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A kept helper is never lifted out of a position that only some paths evaluate.

Lifting ``if i > 0 and h(x[i - 1]):`` to a statement before the ``if`` runs ``h`` and reads ``x[-1]`` when the guard is
false. A helper that returns a value stays where it is, under its guard. A helper that needs out-parameters can be
rewritten only as a statement of its own, so there the kept path refuses (the drivers retry with the helper inlined,
which keeps the guard).
"""

import re

import pytest

from tests.translators.op_oracle import kept_c_source

SHAPES = {"x": "(8,)", "out": "(8,)"}
SCALAR_HELPER = "def pos(v):\n return v * 2.0\n"
ARRAY_HELPER = "def dbl(v):\n return v * 2.0 + 1.0\n"


def source(helper: str, statement: str) -> str:
    return f"import numpy as np\n{helper}def f(x, out):\n for i in range(8):\n  {statement}\n"


def test_a_value_helper_in_the_second_operand_stays_under_its_guard() -> None:
    c = kept_c_source(
        source(SCALAR_HELPER, "if i > 0 and pos(x[i - 1]) > 1.0:\n   out[i] = 1.0"), ["x"], ["out"], SHAPES
    )
    assert re.search(r"i\s*>\s*0\)?\s*&&[^;{]*pos\(", c), c


def test_a_value_helper_in_a_conditional_branch_stays_in_its_branch() -> None:
    c = kept_c_source(source(SCALAR_HELPER, "out[i] = pos(x[i]) if i > 0 else 0.0"), ["x"], ["out"], SHAPES)
    assert re.search(r"\?\s*[^;]*pos\(", c), c


@pytest.mark.parametrize(
    "statement",
    [
        "if i > 0 and np.sum(dbl(x)) > 1.0:\n   out[i] = 1.0",
        "out[i] = np.sum(dbl(x)) if i > 0 else 0.0",
        "if 0 < i < np.sum(dbl(x)):\n   out[i] = 1.0",
    ],
    ids=["and", "branch", "chain"],
)
def test_a_helper_with_out_parameters_in_a_conditionally_evaluated_position_is_refused(statement: str) -> None:
    with pytest.raises(NotImplementedError, match="not rewritten to the helper ABI"):
        kept_c_source(source(ARRAY_HELPER, statement), ["x"], ["out"], SHAPES)


def test_a_helper_with_out_parameters_in_a_while_condition_is_refused() -> None:
    src = (
        f"import numpy as np\n{ARRAY_HELPER}"
        "def f(x, out):\n"
        " i = 0\n"
        " while np.sum(dbl(x)) < 5.0:\n"
        "  out[i] = 1.0\n"
        "  i += 1\n"
    )
    with pytest.raises(NotImplementedError, match="not rewritten to the helper ABI"):
        kept_c_source(src, ["x"], ["out"], SHAPES)


def test_a_helper_with_out_parameters_in_the_first_operand_is_still_lifted() -> None:
    c = kept_c_source(
        source(ARRAY_HELPER, "if np.sum(dbl(x)) > 1.0 and i > 0:\n   out[i] = 1.0"), ["x"], ["out"], SHAPES
    )
    assert "dbl(" in c
