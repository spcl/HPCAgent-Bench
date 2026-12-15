# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A kept helper is never lifted out of a position that only some paths evaluate.

Lifting ``if i > 0 and h(x[i - 1]):`` to a statement before the ``if`` runs ``h`` and reads ``x[-1]`` when the guard is
false. The kept path refuses such a call (the drivers retry with the helper inlined, which keeps the guard).
"""

import pytest

from tests.translators.op_oracle import kept_c_source

SHAPES = {"x": "(8,)", "out": "(8,)"}


def source(statement: str) -> str:
    return f"import numpy as np\ndef pos(v):\n return v * 2.0\ndef f(x, out):\n for i in range(8):\n  {statement}\n"


@pytest.mark.parametrize(
    ("statement", "where"),
    [
        ("if i > 0 and pos(x[i - 1]) > 1.0:\n   out[i] = 1.0", "and/or operand"),
        ("out[i] = pos(x[i]) if i > 0 else 0.0", "branch"),
        ("if 0 < i < pos(x[0]):\n   out[i] = 1.0", "chained comparison"),
    ],
)
def test_a_kept_helper_in_a_conditionally_evaluated_position_is_refused(statement: str, where: str) -> None:
    with pytest.raises(NotImplementedError, match="runs only on some paths"):
        kept_c_source(source(statement), ["x"], ["out"], SHAPES)


def test_a_kept_helper_in_a_while_condition_is_refused() -> None:
    src = (
        "import numpy as np\n"
        "def pos(v):\n"
        " return v * 2.0\n"
        "def f(x, out):\n"
        " i = 0\n"
        " while pos(x[i]) < 5.0:\n"
        "  out[i] = 1.0\n"
        "  i += 1\n"
    )
    with pytest.raises(NotImplementedError, match="while condition"):
        kept_c_source(src, ["x"], ["out"], SHAPES)


def test_a_kept_helper_in_the_first_operand_is_still_lifted() -> None:
    c = kept_c_source(source("if pos(x[i]) > 1.0 and i > 0:\n   out[i] = 1.0"), ["x"], ["out"], SHAPES)
    assert "pos(" in c
