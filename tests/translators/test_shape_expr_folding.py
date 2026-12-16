# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Algebraic folding of shape-token expressions."""

import ast
import itertools

import pytest

from hpcagent_bench.translators.numpyto_common.frontend import fold_shape_expr
from tests.translators.source_module import evaluate

#: (expression, expected folded form).
CASES = [
    ("h + 0", "h"),
    ("h - 0", "h"),
    ("h * 1", "h"),
    ("1 * h", "h"),
    ("0 + h", "h"),
    ("h // 1", "h"),
    ("2 + 3", "5"),
    ("7 // 2", "3"),
    # The identity never fires until the chain's literals are gathered: this is the shape a stride-1, pad-0, kernel-1
    # convolution layer produces, once per nesting level.
    ("(h + 0 - 1) // 1 + 1", "h"),
    ("(((h + 0 - 1) // 1 + 1) + 0 - 1) // 1 + 1", "h"),
    # Padding and kernel do not vanish, they combine: 2 * 3 - 7 is one literal, so the whole pad/kernel adjustment of a
    # stride-2 layer reduces to a single term.
    ("(h + 2 * 3 - 7) // 2 + 1", "(h - 1) // 2 + 1"),
    # A real four-deep densenet extent.
    ("((((width + 6 - 7) // 2 + 1) + 2 - 3) // 2 + 1 + 0 - 1) // 1 + 1", "(width - 1) // 2 // 2 + 1"),
    # A numerator whose every non-constant term is a LITERAL multiple of the divisor: the division is exact on all of
    # them, so the leftover constant is all that is left to round.
    ("(3 * K + 2) // 3", "K"),
    ("3 * ((3 * K + 2) // 3) + 1", "3 * K + 1"),
    ("(6 * K + 4) // 3", "2 * K + 1"),
    ("(4 * a + 2 * b + 3) // 2", "2 * a + b + 1"),
    # A unary minus belongs to the +/- chain, and terms spelled the same combine.
    ("(span + 1) - (-span)", "2 * span + 1"),
    ("x + x", "2 * x"),
    ("a + b - a", "b"),
]

#: Numerators the rule above must NOT touch, with why.


#: Tokens the fold returns byte-identical: one with nothing to gather (the fold is not a reformat), and one that is not
#: a Python expression -- shape tokens are strings from several producers, folding is an optimisation and not a
#: validation, so that one comes back as-is rather than raising.
UNCHANGED = [(expr, expr) for expr in ("h", "arr.shape[0]", "n * m", "(h - 1) // 2 + 1", "n +")]


@pytest.mark.parametrize(("expr", "expected"), [*CASES, *UNCHANGED])
def test_folds_to_expected(expr: str, expected: str) -> None:
    assert fold_shape_expr(expr) == expected


# ``//`` rounds toward -inf, so a rewrite can agree on every positive input and still be wrong.
@pytest.mark.parametrize("values", [range(1, 12), range(-9, 3)], ids=["positive", "negative"])
@pytest.mark.parametrize(("expr", "expected"), CASES)
def test_folding_preserves_value_over_the_integer_range(expr: str, expected: str, values: range) -> None:
    """The folded form must agree with the original on every input, not just on a lucky one."""
    names = sorted({n.id for n in ast.walk(ast.parse(expr, mode="eval")) if isinstance(n, ast.Name)})
    folded = fold_shape_expr(expr)
    for combo in itertools.product(values, repeat=len(names)):
        env = dict(zip(names, combo, strict=False))
        assert evaluate(folded, env) == evaluate(expr, env), (expr, folded, env)


@pytest.mark.parametrize("expr", ["(h + 2) // 2", "(h - 1) // 2 + 1", "h // 2 * 2", "(h + 3) % 4"])
def test_division_is_not_distributed(expr: str) -> None:
    """``//`` rounds toward -inf, so pushing a division through an add is wrong for any operand that is not an exact
    multiple."""
    assert fold_shape_expr(expr) == expr
