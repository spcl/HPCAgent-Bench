# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A helper's MODE guard is a compare, not a bare flag, and it has to fuse just the same."""

import ast

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_common.frontend import is_static_flag_test
from tests.translators.op_oracle import run_op

BACKENDS = ("c", "cpp", "fortran", "numba")

#: Three return paths on a string selector, the shape kl_div_loss ships.
MODE_SRC = (
    "import numpy as np\n"
    "def _reduce(v, mode='mean'):\n"
    " if mode == 'total':\n"
    "  return np.sum(v)\n"
    " if mode == 'first':\n"
    "  return v[0]\n"
    " return np.sum(v) / v.shape[0]\n"
    "def f(x, out):\n"
    " out[0] = _reduce(x * 2.0, mode='total')\n"
)


def flags(*names: str) -> frozenset[str]:
    return frozenset(names)


def test_a_mode_compare_is_a_static_flag_test() -> None:
    """``mode == 'total'`` on a call-site literal is as decidable as a bare ``flag``."""
    test = ast.parse("mode == 'total'", mode="eval").body
    assert is_static_flag_test(test, flags("mode"))
    assert is_static_flag_test(ast.parse("mode != 'total'", mode="eval").body, flags("mode"))
    assert is_static_flag_test(ast.parse("'total' == mode", mode="eval").body, flags("mode"))


@pytest.mark.parametrize(
    ("expr", "reason"),
    [
        ("mode == other", "neither side is a literal, so nothing is decided"),
        ("thing == 'total'", "the name is not a parameter every call site pins to a literal"),
        ("mode < 'total'", "an ordering compare is not a selector"),
        ("mode == 'a' == 'b'", "a chained compare has no single decidable pair"),
    ],
)
def test_an_undecidable_compare_is_not_a_static_flag_test(expr: str, reason: str) -> None:
    assert not is_static_flag_test(ast.parse(expr, mode="eval").body, flags("mode")), reason


def test_the_selected_setup_is_the_one_the_reference_takes() -> None:
    """Every backend, against the numpy reference's own answer."""
    x = np.arange(1.0, 9.0)
    verdicts = run_op(
        MODE_SRC, "f", {"x": x}, {"out": (1,)}, {"N": 8}, shapes={"x": "(N,)", "out": "(N,)"}, backends=BACKENDS
    )
    assert any(v == "ok" for v in verdicts.values()), f"every backend skipped; the comparison never ran: {verdicts}"
    assert all(v == "ok" or v.startswith("skip") for v in verdicts.values()), verdicts
