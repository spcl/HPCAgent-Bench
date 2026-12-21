# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Complex dtype inference and seeding for locals and temporaries."""

import ast
from typing import TYPE_CHECKING

from hpcagent_bench.translators.numpyto_common.ast_build import walk_nodes
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.frontend import dtype_from_constructor
from hpcagent_bench.translators.numpyto_common.frontend.initialize import dtype_from_dtype_arg
from hpcagent_bench.translators.numpyto_common.ir import COMPLEX_FOR_FLOAT
from hpcagent_bench.translators.numpyto_common.lib_nodes.array_methods import ARRAY_METHOD_SHAPE_OPS

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "DTYPE_PRESERVING_FUNCS",
    "DTYPE_PRESERVING_METHODS",
    "REAL_FOR_COMPLEX",
    "REAL_FROM_COMPLEX",
    "ComplexWorkSeed",
    "PromoteMixedComplexIfExp",
    "RealConjDropper",
    "call_complex",
    "ctor_complex_tag",
    "dtype_carrying_operands",
    "infer_complex_dtype",
    "is_conj_call",
    "scalar_expr_complex",
    "seed_complex_work_dtypes",
    "walk_complex",
]

#: numpy functions/accessors that return a REAL value even from a complex operand; the
#: complex walk must not descend into their arguments.
REAL_FROM_COMPLEX: frozenset[str] = frozenset({"real", "imag", "abs", "absolute", "angle", "hypot"})

#: Array methods that carry their receiver's element type through (receiver not in
#: ``node.args``); ``ARRAY_METHOD_SHAPE_OPS`` lists methods whose numpy twin does the same.
DTYPE_PRESERVING_METHODS: frozenset[str] = ARRAY_METHOD_SHAPE_OPS | frozenset({"reshape", "ravel", "flatten"})

#: The same rearrange-don't-convert ops in function spelling (first arg is the typed value);
#: ``*_like`` allocators also belong because ``Y.copy()`` is rewritten to ``np.empty_like(Y)``
#: plus a copy loop before complex typing runs.
DTYPE_PRESERVING_FUNCS: frozenset[str] = frozenset(
    {
        "copy",
        "ascontiguousarray",
        "asarray",
        "array",
        "transpose",
        "conj",
        "conjugate",
        "empty_like",
        "zeros_like",
        "ones_like",
        "full_like",
    }
)


def dtype_carrying_operands(call: ast.Call) -> tuple[str, ...]:
    """The array names whose element dtype ``call`` could carry, best first: the receiver for method
    calls, first argument for function calls. Empty for converting calls (explicit dtype/astype).
    """
    func = call.func
    if not isinstance(func, ast.Attribute) or any(kw.arg == "dtype" for kw in call.keywords):
        return ()
    out: list[str] = []
    for node in ([func.value] if func.attr in DTYPE_PRESERVING_METHODS else []) + (
        [call.args[0]] if func.attr in DTYPE_PRESERVING_FUNCS and call.args else []
    ):
        base = node
        while isinstance(base, ast.Subscript):
            base = base.value
        if isinstance(base, ast.Name):
            out.append(base.id)
    return tuple(out)


def walk_complex(node: ast.AST, name_dtype: "Callable[[str], str | None]") -> str | None:
    """Complex dtype string if ``node`` produces a complex value, else ``None``. Call-aware: real-
    returning calls and ``.real``/``.imag`` are real regardless of operands; complex-preserving
    ops complex iff an operand is.
    """
    if isinstance(node, ast.Constant):
        return "complex128" if isinstance(node.value, complex) else None
    if isinstance(node, ast.Name):
        dt = name_dtype(node.id)
        return dt if dt and dt.startswith("complex") else None
    if isinstance(node, ast.Attribute):
        return None if node.attr in ("real", "imag") else walk_complex(node.value, name_dtype)
    if isinstance(node, ast.Subscript):
        return walk_complex(node.value, name_dtype)
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return None
    if isinstance(node, ast.BinOp):
        return walk_complex(node.left, name_dtype) or walk_complex(node.right, name_dtype)
    if isinstance(node, ast.UnaryOp):
        return walk_complex(node.operand, name_dtype)
    if isinstance(node, ast.IfExp):
        return walk_complex(node.body, name_dtype) or walk_complex(node.orelse, name_dtype)
    if isinstance(node, ast.Call):
        return call_complex(node, name_dtype)
    # Unhandled node type -- fall back to a conservative whole-subtree scan.
    for sub in walk_nodes(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, complex):
            return "complex128"
        if isinstance(sub, ast.Name):
            dt = name_dtype(sub.id)
            if dt and dt.startswith("complex"):
                return dt
    return None


def call_complex(node: ast.Call, name_dtype: "Callable[[str], str | None]") -> str | None:
    """:func:`walk_complex` of a call: real-returning functions are real; an explicit ``dtype=`` or
    ``astype`` decides both ways; otherwise complex iff an argument is (or the receiver, for a
    dtype-preserving method).
    """
    fn = (
        node.func.attr
        if isinstance(node.func, ast.Attribute)
        else node.func.id
        if isinstance(node.func, ast.Name)
        else None
    )
    if fn in REAL_FROM_COMPLEX:
        return None
    ctor_dt = dtype_from_constructor(node)
    if ctor_dt is not None:
        return ctor_dt if ctor_dt.startswith("complex") else None
    for a in node.args:
        r = walk_complex(a, name_dtype)
        if r:
            return r
    if isinstance(node.func, ast.Attribute) and fn in DTYPE_PRESERVING_METHODS:
        return walk_complex(node.func.value, name_dtype)
    return None


def infer_complex_dtype(expr: ast.expr, local_dtypes: dict[str, str]) -> str | None:
    """Return a complex dtype string if ``expr`` produces a complex value, else
    ``None``. Delegates to the call-aware :func:`walk_complex` so a real-returning
    ufunc / accessor of a complex operand is correctly REAL."""
    return walk_complex(expr, local_dtypes.get)


#: Real element type underlying each complex width (inverse of ``ir.COMPLEX_FOR_FLOAT``),
#: used to retag ``.real``/``.imag``/``abs``/``hypot`` temps to the matching real width.
REAL_FOR_COMPLEX: dict[str, str] = {}
for flt, cplx in COMPLEX_FOR_FLOAT.items():
    REAL_FOR_COMPLEX.setdefault(cplx, flt)


def is_conj_call(node: ast.expr) -> ast.expr | None:
    """If ``node`` is a conjugation -- ``np.conj(x)`` / ``np.conjugate(x)`` (free
    function) or ``x.conjugate()`` (method) -- return its single operand ``x``;
    else ``None``. The operand is the value whose conjugate is taken."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return None
    f = node.func
    if f.attr in ("conj", "conjugate") and is_numpy_module(f.value) and len(node.args) == 1:
        return node.args[0]
    if f.attr == "conjugate" and not node.args:
        return f.value
    return None


class RealConjDropper(ast.NodeTransformer):
    """Drop ``conj(x) -> x`` when :func:`walk_complex` proves ``x`` real (Fortran ``CONJG`` requires
    a complex argument).
    """

    __slots__ = ("local_dtypes",)

    def __init__(self, local_dtypes: dict[str, str]) -> None:
        self.local_dtypes = local_dtypes

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Drop a conjugation of a real operand."""
        self.generic_visit(node)
        operand = is_conj_call(node)
        if operand is not None and walk_complex(operand, self.local_dtypes.get) is None:
            return operand
        return node


def ctor_complex_tag(call: ast.Call, local_dtypes: dict[str, str]) -> str | None:
    """Constructor calls whose dtype arg is ``Y.dtype`` / ``np.complexNN`` / ``np_complex`` -> a
    ``complexNN`` tag, else None.
    """
    if not (isinstance(call.func, ast.Attribute) and call.func.attr in ("zeros", "ones", "empty", "eye")):
        return None
    kw = {k.arg: k.value for k in call.keywords}
    da = kw.get("dtype")
    if da is None and call.func.attr != "eye" and len(call.args) > 1:
        da = call.args[1]
    if isinstance(da, ast.Attribute) and da.attr == "dtype" and isinstance(da.value, ast.Name):
        dt = local_dtypes.get(da.value.id)
        return dt if dt and dt.startswith("complex") else None
    spelled = None if da is None else dtype_from_dtype_arg(da)
    return spelled if spelled is not None and spelled.startswith("complex") else None


def scalar_expr_complex(expr: ast.expr, local_dtypes: dict[str, str]) -> bool:
    """True iff a SCALAR arithmetic expression is complex by its DIRECT operands (recursing only
    through BinOp/UnaryOp; does not descend into ``.real``/``.imag`` or real-returning calls).
    """
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, complex)
    if isinstance(expr, ast.Name):
        return (local_dtypes.get(expr.id) or "").startswith("complex")
    if isinstance(expr, ast.Subscript):
        # Bottom out a subscript CHAIN (``deexx[:, ii][ikb]``) at its base Name --
        # the element dtype is the base array's, whatever indexing follows.
        base = expr.value
        while isinstance(base, ast.Subscript):
            base = base.value
        if isinstance(base, ast.Name):
            return (local_dtypes.get(base.id) or "").startswith("complex")
    if isinstance(expr, ast.BinOp):
        return scalar_expr_complex(expr.left, local_dtypes) or scalar_expr_complex(expr.right, local_dtypes)
    if isinstance(expr, ast.UnaryOp):
        return scalar_expr_complex(expr.operand, local_dtypes)
    if isinstance(expr, ast.Call):
        fn = (
            expr.func.attr
            if isinstance(expr.func, ast.Attribute)
            else (expr.func.id if isinstance(expr.func, ast.Name) else "")
        )
        if fn in REAL_FROM_COMPLEX:
            return False
        # Anything else (exp, sqrt, conj, a reshape, an unknown helper) is assumed to CARRY the
        # element type of its arguments: assuming real instead would silently drop an imaginary
        # part, which is the worse failure of the two.
        return any(scalar_expr_complex(a, local_dtypes) for a in expr.args)
    return False


def seed_complex_work_dtypes(
    tree: ast.AST, local_dtypes: dict[str, str], array_dtypes: dict[str, str] | None = None
) -> None:
    """Seed ``local_dtypes`` for complex work-array temps and their derived scalar reads before
    ``promote-true-division`` and ``libnode-expand`` consume those dtypes.

    Otherwise a complex derived scalar is untagged when true-division promotion runs (wrongly
    inserting an ``np.float64`` cast) and :class:`RealConjDropper` treats the array as real and
    drops its ``np.conj``. Reuses the whole-array predicates (:func:`ctor_complex_tag`,
    :func:`scalar_expr_complex`, :func:`walk_complex`), iterated to a fixpoint.
    """
    assigns = [
        (s.targets[0].id, s.value)
        for s in walk_nodes(tree)
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
    ]
    seed = ComplexWorkSeed(local_dtypes, array_dtypes or {})
    changed = True
    while changed:
        changed = False
        for name, value in assigns:
            if name in local_dtypes:
                continue
            dt = seed.dtype_for(value)
            if dt is not None:
                local_dtypes[name] = dt
                changed = True


class ComplexWorkSeed:
    """The complex (or matching real) dtype :func:`seed_complex_work_dtypes` gives a local from the
    value it is bound to."""

    __slots__ = ("array_dtypes", "local_dtypes")

    def __init__(self, local_dtypes: dict[str, str], array_dtypes: dict[str, str]) -> None:
        self.local_dtypes = local_dtypes
        self.array_dtypes = array_dtypes

    def known(self, name: str | None) -> str | None:
        """The recorded element dtype of ``name`` -- a local, else a declared KERNEL array (a
        parameter's dtype lives outside ``local_dtypes``, and an untyped local reads as REAL to
        :class:`RealConjDropper`)."""
        if name is None:
            return None
        dt = self.local_dtypes.get(name)
        return dt if dt is not None else self.array_dtypes.get(name)

    def known_complex(self, name: str | None) -> str | None:
        """The dtype of ``name`` if it is complex, else None."""
        dt = self.known(name)
        return dt if dt and dt.startswith("complex") else None

    def dtype_for(self, value: ast.expr) -> str | None:
        """The complex work dtype a local bound to ``value`` gets, or None."""
        if isinstance(value, ast.Call):
            return self.call_dtype(value)
        # z = A[scalar-index] -- inherit a complex array's element dtype
        if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name):
            return self.known_complex(value.value.id)
        # ephi = apq / m -- a scalar BinOp/UnaryOp over complex operands
        if isinstance(value, (ast.BinOp, ast.UnaryOp)) and scalar_expr_complex(value, self.local_dtypes):
            return "complex128"
        return None

    def call_dtype(self, value: ast.Call) -> str | None:
        """``np.zeros/ones/empty/eye(...)`` from a dtype expression; rearrange/select calls inherit a
        complex operand's dtype; real-returning magnitude ops of complex operands take the matching
        real width.
        """
        ctag = ctor_complex_tag(value, self.local_dtypes)
        if ctag is not None:
            return ctag
        if isinstance(value.func, ast.Attribute):
            for src in dtype_carrying_operands(value):
                sdt = self.known_complex(src)
                if sdt:
                    return sdt
            if value.func.attr == "where" and len(value.args) == 3:
                for arm in value.args[1:]:
                    adt = self.known_complex(arm.id) if isinstance(arm, ast.Name) else None
                    if adt:
                        return adt
        fn = (
            value.func.attr
            if isinstance(value.func, ast.Attribute)
            else value.func.id
            if isinstance(value.func, ast.Name)
            else None
        )
        if fn in REAL_FROM_COMPLEX:
            for sub in walk_nodes(value):
                if isinstance(sub, ast.Name):
                    bdt = self.known_complex(sub.id)
                    if bdt:
                        return REAL_FOR_COMPLEX[bdt]
        return None


class PromoteMixedComplexIfExp(ast.NodeTransformer):
    """Make a mixed real/complex conditional's branches the same type by promoting the real branch
    with a cast-free ``+ 0j`` (strict Fortran ``merge``/numba type unifiers reject real vs
    complex). Numerically identical.
    """

    __slots__ = ("local_dtypes",)

    def __init__(self, local_dtypes: dict[str, str]) -> None:
        self.local_dtypes = local_dtypes

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        """Promote the real branch of a mixed real and complex conditional to complex."""
        self.generic_visit(node)
        body_cplx = scalar_expr_complex(node.body, self.local_dtypes)
        else_cplx = scalar_expr_complex(node.orelse, self.local_dtypes)
        if body_cplx and not else_cplx:
            node.orelse = self.to_complex(node.orelse)
        elif else_cplx and not body_cplx:
            node.body = self.to_complex(node.body)
        return node

    @staticmethod
    def to_complex(e: ast.expr) -> ast.expr:
        """``e + 0j``."""
        return ast.copy_location(ast.BinOp(left=e, op=ast.Add(), right=ast.Constant(value=0j)), e)
