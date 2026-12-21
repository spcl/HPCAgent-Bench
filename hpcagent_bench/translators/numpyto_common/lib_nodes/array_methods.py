# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Array-method spellings (``X.sum()``) routed to their ``np.<name>(X)`` function form."""

import ast
from collections.abc import Iterable

from hpcagent_bench.translators.numpyto_common.ast_build import numpy_attribute
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module

__all__ = ["ARRAY_METHOD_REDUCTIONS", "ARRAY_METHOD_SHAPE_OPS", "ArrayMethodRewriter"]

#: Array methods whose numpy function twin takes the array first and means the same thing, so the
#: method spelling can be routed to it instead of growing a second branch. ``reshape`` is absent on
#: purpose: it has a method branch of its own that resolves a ``-1`` against the receiver.
ARRAY_METHOD_SHAPE_OPS: frozenset[str] = frozenset(
    {
        "copy",
        "transpose",
        "squeeze",
        "clip",
        "round",
        "conj",
        "conjugate",
        "cumsum",
        "cumprod",
        "take",
        "repeat",
        "diagonal",
        "swapaxes",
    }
)

#: Array reduction methods kept separate from shape ops (rank changes). ``sort`` is absent:
#: the method sorts in place while ``np.sort`` returns a copy.
ARRAY_METHOD_REDUCTIONS: frozenset[str] = frozenset(
    {"sum", "prod", "mean", "max", "min", "argmax", "argmin", "std", "var", "any", "all", "ptp"}
)


class ArrayMethodRewriter(ast.NodeTransformer):
    """Normalize ``X.<m>(...)`` to ``np.<m>(X, ...)`` for methods whose numpy twin takes the array
    first (:data:`lib_nodes.ARRAY_METHOD_REDUCTIONS`), so expression receivers lower too.
    A logical sparse receiver keeps its method (not a dense array).
    """

    __slots__ = ("sparse_names",)

    def __init__(self, sparse_names: Iterable[str] | None = None) -> None:
        self.sparse_names = set(sparse_names or ())

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Rewrite an array method call as the NumPy function call."""
        self.generic_visit(node)
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr in ARRAY_METHOD_REDUCTIONS):
            return node
        recv = func.value
        if isinstance(recv, ast.Name) and (is_numpy_module(recv) or recv.id in self.sparse_names):
            return node
        if isinstance(recv, ast.Subscript) and isinstance(recv.value, ast.Name) and recv.value.id in self.sparse_names:
            return node
        return ast.copy_location(
            ast.Call(
                func=numpy_attribute(func.attr),
                args=[recv, *list(node.args)],
                keywords=list(node.keywords),
            ),
            node,
        )
