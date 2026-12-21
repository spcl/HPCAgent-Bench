# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shape-expression arithmetic: exact integer simplification and inlined scalar-dimension locals."""

import ast
import re
from collections.abc import Callable
from functools import lru_cache

from hpcagent_bench.translators.numpyto_common.ast_build import const_int, walk_nodes
from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import IDENT_RE, expand_definitions

__all__ = [
    "FOLD_OPS",
    "IDENT_RE",
    "ShapeArithFolder",
    "binding_counts",
    "collect_inlined_scalar_defs",
    "combine_like_terms",
    "divide_multiple_term",
    "exact_multiple_factor",
    "exact_quotient_with_remainder",
    "fold_shape_expr",
    "gather_add_chain",
    "is_scalar_dim_rhs",
    "literal_axis",
    "resolve_shape_attr_tokens",
    "scaled_term",
    "substitute_inlined_scalar_defs",
]


def resolve_shape_attr_tokens(tokens: tuple[str, ...], parsed_seed: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Replace ``arr.shape[i]`` occurrences in each shape token with the
    ``i``-th element of ``arr``'s seed shape (``A.shape[1]`` -> ``N``)."""

    def repl_(m: "re.Match[str]") -> str:
        arr, idx = m.group(1), int(m.group(2))
        ts = parsed_seed.get(arr)
        if ts is not None and idx < len(ts):
            return str(ts[idx])
        return m.group(0)

    return tuple(re.sub(r"(\w+)\.shape\[(\d+)\]", repl_, str(tok)) for tok in tokens)


def binding_counts(fn: ast.FunctionDef) -> dict[str, int]:
    """How often each name is bound in ``fn`` (tuple targets unpacked); an augmented assignment
    counts twice, so an updated name is never single-assignment."""
    counts: dict[str, int] = {}

    def count(tgt: ast.expr, inc: int) -> None:
        if isinstance(tgt, ast.Name):
            counts[tgt.id] = counts.get(tgt.id, 0) + inc
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for e in tgt.elts:
                count(e, inc)

    for stmt in walk_nodes(fn):
        if isinstance(stmt, ast.AugAssign):
            count(stmt.target, 2)
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                count(t, 1)
    return counts


def collect_inlined_scalar_defs(fn: ast.FunctionDef, prefix: str | None = "__inl") -> dict[str, str]:
    """Map each single-assignment scalar-dimension local under ``fn`` to its RHS (as unparsed text).

    ``prefix`` restricts collection to names starting with it (default ``"__inl"``; ``None``
    collects every such local). Only scalar-expression RHS is collected, never an array.
    """
    # A rebound name is a runtime value (a step counter), not a fixed dimension.
    rebind_counts = binding_counts(fn)
    defs: dict[str, str] = {}
    for stmt in walk_nodes(fn):
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            continue
        name = stmt.targets[0].id
        if name in defs:
            continue
        if prefix is not None and not name.startswith(prefix):
            continue
        if rebind_counts.get(name, 0) > 1:
            continue
        if not is_scalar_dim_rhs(stmt.value):
            continue
        defs[name] = ast.unparse(stmt.value)
    return defs


def is_scalar_dim_rhs(node: ast.expr) -> bool:
    """True when ``node`` is a scalar-dimension expression (Names, int Constants, ``arr.shape[i]``
    and BinOps thereof) rather than an array value.
    """
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Constant):
        return isinstance(node.value, int)
    if isinstance(node, ast.UnaryOp):
        return is_scalar_dim_rhs(node.operand)
    if isinstance(node, ast.BinOp):
        return is_scalar_dim_rhs(node.left) and is_scalar_dim_rhs(node.right)
    # ``arr.shape[i]`` -- Subscript of a ``.shape`` Attribute on a Name.
    return bool(
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "shape"
        and isinstance(node.value.value, ast.Name)
    )


def substitute_inlined_scalar_defs(tokens: tuple[str, ...], defs: dict[str, str]) -> tuple[str, ...]:
    """Rewrite shape ``tokens`` by inlining ``__inl<k>_`` scalar-dim definitions to a fixpoint,
    identifier-boundary safe and cycle-guarded.
    """
    if not defs:
        return tokens

    return tuple(fold_shape_expr(expand_definitions(str(tok), defs)) for tok in tokens)


#: Binary ops foldable on two integer literals. ``/`` is absent on purpose: a shape token divides
#: exactly, but ``a / b`` on ints is a FLOAT in Python and folding it would emit ``3.0`` as an extent.
FOLD_OPS: dict[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
}


def exact_multiple_factor(numerator: ast.expr, denominator: ast.expr) -> int | None:
    """``k`` iff ``numerator`` is literally ``k * denominator`` or ``denominator * k`` (so
    ``(k * x) // x`` folds to ``k``).
    """
    if not isinstance(numerator, ast.BinOp) or not isinstance(numerator.op, ast.Mult):
        return None
    denom_dump = ast.dump(denominator)
    left_k, right_k = const_int(numerator.left), const_int(numerator.right)
    if left_k is not None and ast.dump(numerator.right) == denom_dump:
        return left_k
    if right_k is not None and ast.dump(numerator.left) == denom_dump:
        return right_k
    return None


def divide_multiple_term(term: ast.expr, divisor: int) -> ast.expr | None:
    """``term / divisor`` iff ``term`` is literally a constant multiple of it, else ``None``."""
    if not isinstance(term, ast.BinOp) or not isinstance(term.op, ast.Mult):
        return None
    for const_side, other in ((term.left, term.right), (term.right, term.left)):
        factor = const_int(const_side)
        if factor is None or factor % divisor:
            continue
        quotient = factor // divisor
        return other if quotient == 1 else ast.BinOp(left=ast.Constant(value=quotient), op=ast.Mult(), right=other)
    return None


def exact_quotient_with_remainder(numerator: ast.expr, divisor: int) -> ast.expr | None:
    """``(d*A + c) // d`` -> ``A + c//d`` when every non-constant term is a literal multiple of
    ``d`` (true for either sign of ``A`` and ``c``). Makes shapes like
    ``3 * ((3 * K + 2) // 3) + 1`` compare equal.
    """
    if divisor <= 0:
        return None
    terms: list[tuple[int, ast.expr]] = []
    constant = 0

    def walk(expr: ast.expr, sign: int) -> None:
        nonlocal constant
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
            walk(expr.left, sign)
            walk(expr.right, sign if isinstance(expr.op, ast.Add) else -sign)
            return
        value = const_int(expr)
        if value is None:
            terms.append((sign, expr))
        else:
            constant += sign * value

    walk(numerator, 1)
    if not terms:
        return None
    quotients = [(sign, divide_multiple_term(term, divisor)) for sign, term in terms]
    exact = [(sign, q) for sign, q in quotients if q is not None]
    if len(exact) != len(quotients):
        return None
    lead = next((i for i, (sign, q_) in enumerate(exact) if sign > 0), None)
    if lead is None:
        return None  # the identity still holds; there is just no leading term to rebuild the sum from
    out = exact[lead][1]
    for i, (sign, quotient) in enumerate(exact):
        if i != lead:
            out = ast.BinOp(left=out, op=ast.Add() if sign > 0 else ast.Sub(), right=quotient)
    remainder = constant // divisor  # floor division, so a negative constant carries its own -1
    if remainder:
        out = ast.BinOp(
            left=out, op=ast.Add() if remainder > 0 else ast.Sub(), right=ast.Constant(value=abs(remainder))
        )
    return out


class ShapeArithFolder(ast.NodeTransformer):
    """Simplify a shape expression using integer identities valid for every value: literal folds,
    ``x + 0``/``x * 1``/``x // 1`` collapse, ``(k * x) // x`` -> ``k``, and literal gathering in
    ``+``/``-`` chains. No other ``//`` distribution.
    """

    __slots__ = ()

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        """Fold a binary operation of constants, or simplify it by an integer identity."""
        self.generic_visit(node)
        left, right = const_int(node.left), const_int(node.right)
        op = FOLD_OPS.get(type(node.op))
        if op is not None and left is not None and right is not None:
            return ast.copy_location(ast.Constant(value=op(left, right)), node)
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and left is not None and right not in (None, 0):
            value = left // right if isinstance(node.op, ast.FloorDiv) else left % right
            return ast.copy_location(ast.Constant(value=value), node)
        if isinstance(node.op, ast.FloorDiv) and right is None:
            factor = exact_multiple_factor(node.left, node.right)
            if factor is not None:
                return ast.copy_location(ast.Constant(value=factor), node)
        if isinstance(node.op, ast.FloorDiv) and right is not None:
            quotient = exact_quotient_with_remainder(node.left, right)
            if quotient is not None:
                return ast.copy_location(ast.fix_missing_locations(quotient), node)
        # Identities. Commutative ones match either side; ``x - 0`` and ``x // 1`` only the right,
        # since ``0 - x`` negates and ``1 // x`` does not simplify.
        if isinstance(node.op, (ast.Add, ast.Mult)):
            unit = 0 if isinstance(node.op, ast.Add) else 1
            if right == unit:
                return node.left
            if left == unit:
                return node.right
        if isinstance(node.op, ast.Sub) and right == 0:
            return node.left
        if isinstance(node.op, ast.FloorDiv) and right == 1:
            return node.left
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return gather_add_chain(node)
        return node


def scaled_term(coefficient: int, term: ast.expr) -> ast.expr:
    """``term`` for a coefficient of 1, else ``coefficient * term``."""
    if coefficient == 1:
        return term
    return ast.BinOp(left=ast.Constant(value=coefficient), op=ast.Mult(), right=term)


def combine_like_terms(terms: list[tuple[int, ast.expr]]) -> list[tuple[int, ast.expr]]:
    """Sum signs of structurally identical terms (``ast.dump``), dropping zero results; keeps first-
    appearance order.
    """
    order: list[str] = []
    coefficients: dict[str, int] = {}
    nodes: dict[str, ast.expr] = {}
    for sign, term in terms:
        key = ast.dump(term)
        if key not in coefficients:
            order.append(key)
            nodes[key] = term
        coefficients[key] = coefficients.get(key, 0) + sign
    return [(coefficients[key], nodes[key]) for key in order if coefficients[key]]


def gather_add_chain(node: ast.BinOp) -> ast.expr:
    """Fold a ``+``/``-`` chain's literal terms (``((h + 6) - 7) + 1`` -> ``h``) and combine
    repeated symbols (``(span + 1) - (-span)`` -> ``2 * span + 1``). Makes nested helper
    output-size expressions collapse.
    """
    terms: list[tuple[int, ast.expr]] = []
    total = 0

    def walk(expr: ast.expr, sign: int) -> None:
        nonlocal total
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
            walk(expr.left, sign)
            walk(expr.right, sign if isinstance(expr.op, ast.Add) else -sign)
            return
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
            walk(expr.operand, sign if isinstance(expr.op, ast.UAdd) else -sign)
            return
        value = const_int(expr)
        if value is None:
            terms.append((sign, expr))
        else:
            total += sign * value

    walk(node, 1)
    terms = combine_like_terms(terms)
    if not terms or all(sign < 0 for sign, unused in terms):
        return node  # a bare literal, or a fully-negated chain -- rebuilding it gains nothing
    lead = next(i for i, (sign, unused) in enumerate(terms) if sign > 0)
    out = scaled_term(*terms[lead])
    for i, (sign, term) in enumerate(terms):
        if i == lead:
            continue
        out = ast.BinOp(left=out, op=ast.Add() if sign > 0 else ast.Sub(), right=scaled_term(abs(sign), term))
    if total:
        out = ast.BinOp(left=out, op=ast.Add() if total > 0 else ast.Sub(), right=ast.Constant(value=abs(total)))
    return ast.copy_location(ast.fix_missing_locations(out), node)


@lru_cache(maxsize=None, typed=True)
def fold_shape_expr(text: str) -> str:
    """Simplify a shape-token expression, returning ``text`` unchanged if it does not parse.

    Cached (pure in ``text``) and erases inlining-induced ``+ 0`` / ``// 1`` noise so nested
    helper extents stay short.
    """
    if not isinstance(text, str) or not any(c in text for c in "+-*/"):
        return text
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return text
    return ast.unparse(ShapeArithFolder().visit(tree).body)


def literal_axis(sl: ast.expr) -> int | None:
    """The integer axis of a ``.shape[k]`` read, or ``None`` when it is not a literal one."""
    return const_int(sl)
