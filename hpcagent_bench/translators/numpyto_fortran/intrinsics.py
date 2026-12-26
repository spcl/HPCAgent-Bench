# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Which numpy calls the Fortran backend renders as an intrinsic instead of a loop nest."""

import ast
from collections.abc import Sequence

from hpcagent_bench.translators.numpyto_common.ast_build import walk_nodes
from hpcagent_bench.translators.numpyto_common.lib_nodes import iter_extent_of, shape_exprs_equal

__all__ = [
    "AXIS_REDUCTIONS",
    "ELEMENTWISE_INTRINSICS",
    "EXTENT_OPS",
    "FLOAT_KINDS",
    "FLOAT_SLOTS",
    "NATIVE_WHOLE_ARRAY_REDUCTIONS",
    "SHAPE_INTRINSICS",
    "conformable_operands",
    "is_extent_expr",
    "literal_axis",
    "operand_is_float",
    "renders_natively",
    "reshape_dims",
    "slot_is_float",
]

#: ``(module, attr)`` keys whose Fortran intrinsic reduces the whole array to a scalar AND agrees with numpy on a
#: FLOATING operand.
NATIVE_WHOLE_ARRAY_REDUCTIONS = frozenset(
    {
        ("np", "sum"),
        ("np", "prod"),
        ("np", "mean"),
        ("np", "linalg.norm"),
    }
)

#: Elementwise ops with a Fortran intrinsic that takes whole arrays.
ELEMENTWISE_INTRINSICS = frozenset({("np", "where")})

#: Ops whose Fortran intrinsic RESHAPES rather than reduces.
SHAPE_INTRINSICS = frozenset({("np", "reshape")})


def reshape_dims(call: ast.Call) -> tuple[ast.expr, ...] | None:
    """``call``'s newshape as explicit extent expressions, or ``None`` when RESHAPE cannot take it."""
    if len(call.args) != 2:
        return None
    for kw in call.keywords:
        if kw.arg != "order":
            return None
        if not (isinstance(kw.value, ast.Constant) and str(kw.value.value).upper() == "C"):
            return None
    shape = call.args[1]
    if not isinstance(shape, (ast.Tuple, ast.List)):
        return None
    if not all(is_extent_expr(e) for e in shape.elts):
        return None
    return tuple(shape.elts)


#: Arithmetic an extent may be built from.
EXTENT_OPS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div, ast.Mod)


def is_extent_expr(node: ast.expr) -> bool:
    """An extent Fortran can spell: non-negative integer arithmetic over symbols."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, int) and not isinstance(node.value, bool) and node.value >= 0
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, EXTENT_OPS):
        return is_extent_expr(node.left) and is_extent_expr(node.right)
    return False


#: ``(module, attr)`` keys whose Fortran intrinsic also takes a ``dim=``, reducing ONE axis.
AXIS_REDUCTIONS = frozenset(
    {
        ("np", "sum"),
        ("np", "prod"),
        ("np", "mean"),
    }
)


def literal_axis(call: ast.Call) -> int | None:
    """``call``'s axis as a single literal int, or ``None`` when it is anything else."""
    if any(k.arg in ("keepdims", "dtype", "out", "where", "initial") for k in call.keywords):
        return None
    axis = next((k.value for k in call.keywords if k.arg == "axis"), None)
    if axis is None and len(call.args) > 1:
        axis = call.args[1]
    if isinstance(axis, ast.Constant) and isinstance(axis.value, int) and not isinstance(axis.value, bool):
        return axis.value
    return None


#: Element types on which the kept intrinsics agree with numpy exactly.
FLOAT_KINDS = ("float", "double", "real", "complex")

#: numpy op -> which argument slots must be a floating array for the claim to be safe.
FLOAT_SLOTS: dict[str, tuple[int, ...]] = {"where": (1, 2)}


def slot_is_float(node: ast.expr, dtypes: dict[str, str]) -> bool:
    """A float array Name, or a float literal -- the two things ``MERGE`` can hold side by side."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, float)
    if not isinstance(node, ast.Name):
        return False
    dtype = dtypes.get(node.id)
    return bool(dtype) and dtype is not None and any(dtype.startswith(k) for k in FLOAT_KINDS)


def operand_is_float(call: ast.Call, dtypes: dict[str, str]) -> bool:
    """True only on POSITIVE evidence that the operand is a floating array."""
    attr = call.func.attr if isinstance(call.func, ast.Attribute) else ""
    slots = FLOAT_SLOTS.get(attr, (0,))
    if len(call.args) <= max(slots):
        return False
    return all(slot_is_float(call.args[i], dtypes) for i in slots)


def conformable_operands(args: Sequence[ast.expr], shapes: dict[str, tuple[str, ...]]) -> bool:
    """True when every array operand already has the SAME shape, with no broadcasting anywhere."""
    extents: list[list[str]] = []
    for arg in args:
        for sub in walk_nodes(arg):
            if isinstance(sub, ast.Constant) and sub.value is None:
                return False
        if isinstance(arg, ast.Constant):
            continue  # a scalar branch conforms with anything
        ext = iter_extent_of(arg, shapes)
        if ext is None:
            return False
        extents.append([ast.unparse(e) for e in ext])
    if len({len(e) for e in extents}) > 1:
        return False
    # Same rank is not conformance: a size-1 axis (an ``(N, 1)`` mask against ``(N, M)`` branches) broadcasts in numpy,
    # and MERGE then ran over the mask's one column and left the rest unset.
    return all(
        shape_exprs_equal(a, b) or a == b for other in extents[1:] for a, b in zip(extents[0], other, strict=True)
    )


def renders_natively(
    key: tuple[str, str], call: ast.Call, shapes: dict[str, tuple[str, ...]], dtypes: dict[str, str]
) -> bool:
    """True when Fortran has an intrinsic for ``call`` and lowering should leave it alone."""
    # The float gate belongs to the REDUCTIONS (integer overflow, LOGICAL operands, integer division in mean).
    if key in SHAPE_INTRINSICS:
        dims = reshape_dims(call)
        if dims is None or not isinstance(call.args[0], ast.Name):
            return False
        src = shapes.get(call.args[0].id)
        if not src:
            return False
        # RESHAPE REQUIRES the counts to match (there is no PAD here); the loop nest merely indexes, so a corpus whose
        # declared extents disagree has to keep the nest rather than fail to build.
        want = " * ".join(f"({ast.unparse(d)})" for d in dims)
        have = " * ".join(f"({t})" for t in src)
        return want == have or shape_exprs_equal(want, have)
    if not operand_is_float(call, dtypes):
        return False
    if key in ELEMENTWISE_INTRINSICS and len(call.args) == 3 and not call.keywords:
        return conformable_operands(call.args, shapes)
    if key in NATIVE_WHOLE_ARRAY_REDUCTIONS and len(call.args) == 1 and not call.keywords:
        return True
    if key not in AXIS_REDUCTIONS:
        return False
    axis = literal_axis(call)
    if axis is None:
        return False
    operand = call.args[0]
    if not isinstance(operand, ast.Name):
        return False
    shape = shapes.get(operand.id)
    if not shape:
        return False
    rank = len(shape)
    return -rank <= axis < rank
