# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbolic shape tokens: alias substitution and extent equality."""

import ast
import re
from functools import lru_cache
from typing import TYPE_CHECKING

from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import expand_definitions

__all__ = [
    "DIM_EXPAND_ROUNDS",
    "DIM_IDENT_RE",
    "DIM_PROBE_POINTS",
    "NP_ZEROS_ALIASES",
    "SHAPE_READ_RE",
    "constant_difference",
    "dims_agree",
    "shape_exprs_differ_numerically",
    "shape_exprs_equal",
    "static_shape_of",
    "substitute_dim_aliases",
    "sympify_shape",
]

if TYPE_CHECKING:
    from collections.abc import Callable

    import sympy


#: ``np.zeros_like`` etc. share a shape with another array. The
#: rewriter at the lower() level translates these into a local-array
#: declaration the existing ``ZerosRewriter`` already understands.
NP_ZEROS_ALIASES: tuple[str, ...] = (
    "zeros",
    "empty",
    "zeros_like",
    "empty_like",
    "ones",
    "ones_like",
    "ndarray",  # ``np.ndarray((I, J, K), dtype=...)`` -- raw uninitialised
    # allocator used by gt4py-derived weather kernels (vadv).
    # Same shape harvest as ``np.empty``.
)


def static_shape_of(expr: ast.expr, axis: int, shape_table: dict[str, tuple[str, ...]]) -> str | None:
    """Static (loop-var-free) shape token for an axis of an expression, or None; Subscript returns the source array's full declared axis size."""
    if isinstance(expr, ast.Name):
        shape = shape_table.get(expr.id)
        if shape and axis < len(shape):
            return shape[axis]
    if isinstance(expr, ast.Subscript):
        name = expr.value.id if isinstance(expr.value, ast.Name) else None
        shape = shape_table.get(name) if name else None
        if shape:
            # Skip non-Slice axes to align with the array's full rank.
            sl = expr.slice
            axes = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            slice_count = 0
            for i, ax in enumerate(axes):
                if isinstance(ax, ast.Slice):
                    if slice_count == axis and i < len(shape):
                        return shape[i]
                    slice_count += 1
    return None


#: Single identifier inside a shape-token string, matched on word boundaries so substituting ``c``
#: never hits ``channels`` or ``__inl6_c``.
DIM_IDENT_RE = re.compile(r"[A-Za-z_]\w*")

#: ``arr.shape[i]`` inside a shape token -- a DIMENSION read, resolvable against the shape table.
SHAPE_READ_RE = re.compile(r"(\w+)\.shape\[(\d+)\]")

#: Cap on alternating alias/shape-read expansion rounds. Each round can expose new names, so the
#: two rewrites do not reach a joint fixpoint in one pass; a chain deeper than this is pathological
#: and stopping early only costs a declined matmul.
DIM_EXPAND_ROUNDS: int = 8


def substitute_dim_aliases(
    token: str, aliases: dict[str, str], shape_table: dict[str, tuple[str, ...]] | None = None
) -> str:
    """Rewrite one shape token into the kernel's parameter vocabulary to a fixpoint, expanding
    dimension aliases and resolving shape reads via ``shape_table``. Cycle-guarded.
    """

    def resolve_shape_reads(text: str, table: dict[str, tuple[str, ...]]) -> str:

        def repl(m: "re.Match") -> str:
            shape = table.get(m.group(1))
            idx = int(m.group(2))
            if shape is None or idx >= len(shape):
                return m.group(0)
            return "(" + str(shape[idx]) + ")"

        return SHAPE_READ_RE.sub(repl, text)

    # Each round is aliases-to-fixpoint then shape reads; repeat only when a shape read
    # resolved, else a self-referential def would grow one level per round.
    text = str(token)
    for unused in range(DIM_EXPAND_ROUNDS):
        grown = expand_definitions(text, aliases)
        if not shape_table:
            return grown
        resolved = resolve_shape_reads(grown, shape_table)
        if resolved == grown:
            return grown
        text = resolved
    return text


@lru_cache(maxsize=None, typed=True)
def sympify_shape(text: str) -> "sympy.Expr | None":
    """``text`` as a sympy expression, or ``None`` when it does not parse.

    Every non-call identifier is bound to an integral non-negative Symbol first, so dimension
    names like ``N``/``S``/``E`` do not collide with sympy's own namespace and integer extents
    like ``(2 * oh) // 2`` simplify. Keyed on the string.
    """
    import sympy  # Deferred: sympy costs ~100s of ms to import and most kernels never reach here.

    # An unresolved ``A.shape[i]`` is not sympy syntax but a fixed extent: fold it to an atom. Both
    # sides mangle the same way, so the surrounding arithmetic still cancels.
    text = SHAPE_READ_RE.sub(lambda m: f"__shp_{m.group(1)}_{m.group(2)}", text)
    # ``a // b`` and ``int_floor(a, b)`` are one quantity in two spellings; normalise onto
    # sympy's ``floor`` so integer symbols cancel (``floor(2*oh/2)`` -> ``oh``).
    names: dict[str, Callable[..., sympy.Expr] | sympy.Symbol] = {
        "int_floor": lambda a, b: sympy.floor(a / b),
        "int_ceil": lambda a, b: sympy.ceiling(a / b),
    }
    for m in DIM_IDENT_RE.finditer(text):
        if text[m.end() : m.end() + 1] != "(":  # a call target is a function, not a dimension
            names[m.group()] = sympy.Symbol(m.group(), integer=True, nonnegative=True)
    try:
        # the sympy stubs' ``sympify`` overloads omit the ``locals`` parameter
        return sympy.sympify(text, locals=names)  # pyright: ignore[reportCallIssue]
    except (SyntaxError, TypeError, AttributeError, ValueError, IndexError, sympy.SympifyError):
        # ``sympify`` evaluates the token, so any parser exception (even IndexError) means None,
        # read as not-equal and declined.
        return None


#: Integer points the numeric refutation evaluates at. Two of them, because a single point lets a
#: pair coincide by accident (``2 * a`` and ``a + 7`` both give 14 at ``a = 7``), and fixed rather
#: than random so a verdict never depends on the run.
DIM_PROBE_POINTS: tuple[tuple[int, ...], ...] = ((7, 11, 13, 17, 19, 23, 29, 31), (3, 41, 5, 37, 2, 43, 11, 47))


def shape_exprs_differ_numerically(ea: "sympy.Expr", eb: "sympy.Expr") -> bool:
    """``True`` when the two expressions disagree at one integer point, refuting equality in
    microseconds. Agreement proves nothing (falls through to symbolic compare).
    """
    symbols = sorted(ea.free_symbols | eb.free_symbols, key=str)
    if not symbols or len(symbols) > len(DIM_PROBE_POINTS[0]):
        return False
    for values in DIM_PROBE_POINTS:
        point: dict[sympy.Basic | complex, sympy.Basic | complex] = dict(zip(symbols, values, strict=False))
        try:
            va, vb = ea.subs(point), eb.subs(point)
        except (TypeError, ValueError, ZeroDivisionError):
            return False
        if not (va.is_number and vb.is_number):
            return False
        if va != vb:
            return True
    return False


@lru_cache(maxsize=None, typed=True)
def shape_exprs_equal(sa: str, sb: str) -> bool:
    """``True`` when two alias-substituted shape expressions denote the same extent.

    Memoized; fast rungs (expand, numerical refutation) answer before sympy ``simplify``. Pure in
    its arguments.
    """
    import sympy  # Deferred, as in sympify_shape.

    ea, eb = sympify_shape(sa), sympify_shape(sb)
    if ea is None or eb is None:
        return False
    try:
        diff = ea - eb
        if sympy.expand(diff) == 0:
            return True
        if diff.is_polynomial():
            return False  # An expanded polynomial is canonical: non-zero here means non-zero.
        if shape_exprs_differ_numerically(ea, eb):
            return False
        return bool(sympy.simplify(diff) == 0)
    except (TypeError, AttributeError, ValueError):
        return False


def constant_difference(sa: str, sb: str) -> int | None:
    """``sa - sb`` when constant for every value of the symbols, else ``None``. Uses
    :func:`sympify_shape`'s parsing so ``//`` and ``int_floor`` cancel the same way.
    """
    import sympy  # Deferred, as in sympify_shape.

    ea, eb = sympify_shape(sa), sympify_shape(sb)
    if ea is None or eb is None:
        return None
    try:
        diff = sympy.expand(ea - eb)
    except (TypeError, AttributeError, ValueError):
        return None
    return int(diff) if diff.is_Integer else None


def dims_agree(
    a: str, b: str, aliases: dict[str, str] | None = None, shape_table: dict[str, tuple[str, ...]] | None = None
) -> bool:
    """``True`` when two shape tokens denote the same extent: literal equality; equality after
    :func:`substitute_dim_aliases`; then symbolic compare. Unresolvable is false (a wrong true
    miscompiles).
    """
    if a == b:
        return True
    if not aliases and not shape_table:
        return False
    sa = substitute_dim_aliases(a, aliases or {}, shape_table)
    sb = substitute_dim_aliases(b, aliases or {}, shape_table)
    if sa == sb:
        return True
    # Order-insensitive key: both rungs above are symmetric and so is a zero difference, so
    # ``(a, b)`` and ``(b, a)`` must not occupy two cache entries.
    return shape_exprs_equal(sa, sb) if sa <= sb else shape_exprs_equal(sb, sa)
