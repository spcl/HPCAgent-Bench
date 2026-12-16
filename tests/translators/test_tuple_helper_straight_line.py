# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A tuple-returning helper is spliced even when it computes locals first, or is called by a sibling."""

import ast
import itertools

import pytest

from hpcagent_bench.translators.numpyto_common.frontend import folded_straight_line, return_expression
from tests.translators.source_module import evaluate, run_source

#: ``_tap_span``'s exact shape: locals INTERLEAVED with guarded returns, and a docstring first.
TAP_SPAN = (
    "def _tap_span(in_size, out_size, stride, padding, k):\n"
    '    """Valid input/output slice bounds for one kernel tap."""\n'
    "    offset = k - padding\n"
    "    iz_lo = 0 if offset >= 0 else (-offset + stride - 1) // stride\n"
    "    rhs = out_size - 1 - offset\n"
    "    if rhs < 0 or iz_lo >= in_size:\n"
    "        return iz_lo, iz_lo, 0, 0\n"
    "    iz_hi = min(in_size, rhs // stride + 1)\n"
    "    if iz_hi <= iz_lo:\n"
    "        return iz_lo, iz_lo, 0, 0\n"
    "    oz_lo = iz_lo * stride + offset\n"
    "    oz_hi = oz_lo + (iz_hi - iz_lo - 1) * stride + 1\n"
    "    return iz_lo, iz_hi, oz_lo, oz_hi\n"
)


def parse(src: str) -> ast.FunctionDef:
    return next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef))


def test_a_docstring_does_not_stop_the_fold() -> None:
    folded = folded_straight_line(parse(TAP_SPAN).body)
    assert [type(s).__name__ for s in folded] == ["If", "If", "Return"]


@pytest.mark.parametrize(
    "helper",
    [
        # One substitution cannot stand for two values, so a name bound twice refuses outright rather than folding
        # whichever binding it saw last.
        "def f(a):\n    t = a + 1\n    t = t * 2\n    return t, t\n",
        # A local reassigned inside a branch is live differently on each path; substituting its first value into the
        # reads after the branch would silently compute the wrong bound.
        "def f(a, c):\n    t = a + 1\n    if c:\n        t = 0\n    return t, t\n",
        # Only assignments, guards and returns.
        "def f(a, n):\n    t = a\n    for i in range(n):\n        t = t + i\n    return t, t\n",
    ],
    ids=["rebound_local", "guard_rebinds_a_folded_local", "statement_the_fold_cannot_express"],
)
def test_a_helper_the_fold_cannot_express_declines(helper: str) -> None:
    assert folded_straight_line(parse(helper).body) is None


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_the_folded_expression_computes_what_the_helper_computes(stride: int) -> None:
    """The whole point."""
    fn = parse(TAP_SPAN)
    scope: dict = {}
    scope.update({"min": min})
    run_source(ast.Module(body=[fn], type_ignores=[]), scope, "<tap>")
    original = scope["_tap_span"]
    folded = ast.unparse(return_expression(folded_straight_line(fn.body)))
    for in_size, out_size, padding, k in itertools.product(range(1, 7), range(1, 9), range(3), range(4)):
        env = {"in_size": in_size, "out_size": out_size, "stride": stride, "padding": padding, "k": k}
        assert tuple(original(in_size, out_size, stride, padding, k)) == tuple(evaluate(folded, {"min": min, **env})), (
            env
        )
