# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Small syntax desugarings: membership tests, constant-range comprehensions, ``dace.map`` loops."""

import ast
import copy
import itertools

from hpcagent_bench.translators.numpyto_common.ast_build import const_int, literal_loads

__all__ = [
    "MembershipToComparisons",
    "UnrollConstRangeComprehension",
    "const_range_len",
]


class MembershipToComparisons(ast.NodeTransformer):
    """``x in (a, b)`` -> ``x == a or x == b`` (and ``not in`` -> ``!=`` and-chain). Only literal
    tuple/list sequences; membership against an array is a numpy search.
    """

    __slots__ = ()

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        """Rewrite a membership test in a literal sequence as comparisons."""
        self.generic_visit(node)
        if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.In, ast.NotIn)):
            return node
        operand = node.comparators[0]
        if not isinstance(operand, (ast.Tuple, ast.List)) or not operand.elts:
            return node
        negated = isinstance(node.ops[0], ast.NotIn)
        op: ast.cmpop = ast.NotEq() if negated else ast.Eq()
        terms: list[ast.expr] = [
            ast.Compare(left=copy.deepcopy(node.left), ops=[copy.deepcopy(op)], comparators=[copy.deepcopy(e)])
            for e in operand.elts
        ]
        joined = terms[0] if len(terms) == 1 else ast.BoolOp(op=ast.And() if negated else ast.Or(), values=terms)
        return ast.copy_location(joined, node)


class UnrollConstRangeComprehension(ast.NodeTransformer):
    """``[e(i, j) for i in range(2) for j in range(3)]`` -> explicit list when every generator
    walks a constant ``range`` with no ``if``. Symbolic bounds, filters or other iterables are left
    alone.
    """

    __slots__ = ()

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        """Unroll a comprehension over constant ranges into a list literal."""
        self.generic_visit(node)
        names, ranges = [], []
        for gen in node.generators:
            trip = const_range_len(gen)
            if trip is None or not isinstance(gen.target, ast.Name):
                return node
            names.append(gen.target.id)
            ranges.append(trip)
        elts: list[ast.expr] = []
        for combo in itertools.product(*(range(n) for n in ranges)):
            bound = dict(zip(names, combo, strict=False))
            elts.append(literal_loads(bound).visit(copy.deepcopy(node.elt)))
        return ast.copy_location(ast.List(elts=elts, ctx=ast.Load()), node)


def const_range_len(gen: ast.comprehension) -> int | None:
    """Trip count of ``for _ in range(<int>)`` with no ``if``, else ``None``."""
    if gen.ifs or gen.is_async:
        return None
    it = gen.iter
    if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and len(it.args) == 1):
        return None
    return const_int(it.args[0])
