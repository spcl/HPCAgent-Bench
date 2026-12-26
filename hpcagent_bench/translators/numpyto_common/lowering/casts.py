# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scalar casts and numpy true division."""

import ast

from hpcagent_bench.translators.numpyto_common.ast_build import numpy_attribute
from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import is_integer_expr

__all__ = ["BuiltinCastRewriter", "ScalarFloatTagger", "TrueDivisionPromoter"]


class BuiltinCastRewriter(ast.NodeTransformer):
    """Drop Python's ``float(x)`` cast: in C/Fortran the surrounding operation promotes
    automatically, and ``float(x)`` is not valid C.

    ``int(x)`` is kept: it is a value-changing truncation and a barrier preventing int-ness from
    propagating backward into a float source; native emitters render it (``(int)(x)`` /
    ``INT(x, kind)``).
    """

    __slots__ = ()

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        """Keep a ``float(x)`` operand of a true division as an explicit cast."""
        # True-division barrier: a ``float(x)`` operand of ``/`` must be PRESERVED, not dropped
        # (numpy true division). Rewrite it to ``np.float64(x)`` BEFORE generic_visit drops float.
        if isinstance(node.op, ast.Div):
            node.left = self.keep_float_as_cast(node.left)
            node.right = self.keep_float_as_cast(node.right)
        self.generic_visit(node)
        return node

    @staticmethod
    def keep_float_as_cast(operand: ast.expr) -> ast.expr:
        """``float(x)`` respelled as ``np.float64(x)``; any other operand unchanged."""
        if (
            isinstance(operand, ast.Call)
            and isinstance(operand.func, ast.Name)
            and operand.func.id == "float"
            and len(operand.args) == 1
        ):
            return ast.copy_location(
                ast.Call(
                    func=numpy_attribute("float64"),
                    args=list(operand.args),
                    keywords=[],
                ),
                operand,
            )
        return operand

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Drop a ``float(x)`` cast."""
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "float" and len(node.args) == 1:
            return node.args[0]
        return node


class ScalarFloatTagger(ast.NodeVisitor):
    """Tag a local scalar float when its defining expression is provably non-integer, so
    :func:`is_integer_expr` does not read it as integer and :class:`TrueDivisionPromoter` does
    not fire on a float divide. Visits in source order and only adds provable float tags.
    """

    __slots__ = ("array_names", "tags")

    def __init__(self, tags: dict[str, str], array_names: set[str]) -> None:
        self.tags = tags
        self.array_names = array_names

    def visit_Assign(self, node: ast.Assign) -> None:
        """Tag a local scalar as float when its defining expression is not integer."""
        self.generic_visit(node)
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            return
        name = node.targets[0].id
        if name in self.tags or name in self.array_names:
            return
        if not is_integer_expr(node.value, self.tags, self.array_names):
            self.tags[name] = "float64"


class TrueDivisionPromoter(ast.NodeTransformer):
    """numpy ``/`` is true division: int / int -> float64. Wrap both operands of an all-integer
    division in ``np.float64(...)`` (rendered ``(double)(x)`` / ``REAL(x, kind=c_double)``) to
    force a floating divide; float/complex operands are left untouched and ``//`` (FloorDiv) is
    handled elsewhere. The cast stays fp64 even on an fp32 emit because numpy's int/int result
    is float64; it is only correct when the operands really are integers, so the dtype table
    must be complete (:class:`ScalarFloatTagger`).
    """

    __slots__ = ("array_names", "local_dtypes")

    def __init__(self, local_dtypes: dict[str, str], array_names: set[str]) -> None:
        self.local_dtypes = local_dtypes or {}
        self.array_names = array_names or set()

    @staticmethod
    def as_f64(node: ast.expr) -> ast.expr:
        """``node`` wrapped in ``np.float64``."""
        return ast.copy_location(
            ast.Call(
                func=numpy_attribute("float64"),
                args=[node],
                keywords=[],
            ),
            node,
        )

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        """Promote an integer by integer division to float64."""
        self.generic_visit(node)
        if (
            isinstance(node.op, ast.Div)
            and is_integer_expr(node.left, self.local_dtypes, self.array_names)
            and is_integer_expr(node.right, self.local_dtypes, self.array_names)
        ):
            node.left = self.as_f64(node.left)
            node.right = self.as_f64(node.right)
        return node
