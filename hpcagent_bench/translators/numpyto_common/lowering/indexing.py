# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Subscript entry helpers shared by the view and chain rewrites."""

import ast
import copy
from collections.abc import Sequence

from hpcagent_bench.translators.numpyto_common.ast_build import const_int
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import (
    const_,
    slice_axes,
    slice_step_any,
    step_is_negative,
)
from hpcagent_bench.translators.numpyto_common.lowering.mathfuncs import MATH_BUILTINS
from hpcagent_bench.translators.numpyto_common.lowering.shape_reads import is_newaxis
from hpcagent_bench.translators.numpyto_common.subscripts import is_full_slice

__all__ = [
    "LOWERED_ELEMENTWISE",
    "advanced_runs",
    "basic_axis_count",
    "binop",
    "broadcast_reshape_entries",
    "compose_kept_axis",
    "gather_slice_offset",
    "has_any_slice",
    "has_negative_step",
    "is_fancy_dim",
    "iter_var_name",
    "name_of_subscript",
    "np_func_name",
    "rebases_onto_view_axis",
    "shift_index",
    "slice_free_gather_layout",
    "view_offset",
    "view_scale",
]


def has_any_slice(node: ast.expr) -> bool:
    """``True`` iff ``node`` is a subscript whose dim list contains a ``Slice``."""
    if not isinstance(node, ast.Subscript):
        return False
    return any(isinstance(d, ast.Slice) for d in slice_axes(node))


def broadcast_reshape_entries(node: ast.Subscript) -> list[ast.expr] | None:
    """The entries of a pure broadcast-reshape, only ``:`` and newaxis with at least one ``:``, else ``None``."""
    entries = slice_axes(node)
    pure = all(is_full_slice(e) or is_newaxis(e) for e in entries) and any(is_full_slice(e) for e in entries)
    return entries if pure else None


def advanced_runs(dims: Sequence[ast.expr]) -> list[list[int]]:
    """Group subscript positions into maximal runs of advanced entries (a plain scalar counts as
    advanced; only Slice/newaxis breaks a run). Two or more runs means numpy moves the broadcast
    result to the front.
    """
    runs: list[list[int]] = []
    cur: list[int] = []
    for i, d in enumerate(dims):
        if isinstance(d, ast.Slice) or is_newaxis(d):
            if cur:
                runs.append(cur)
                cur = []
        else:
            cur.append(i)
    if cur:
        runs.append(cur)
    return runs


def slice_free_gather_layout(
    dims: Sequence[ast.expr], run_rank: int, source_rank: int
) -> tuple[list[ast.expr], int, int, int]:
    """``(entries reading a source axis, first result axis of broadcast block, result rank, implicit trailing axes)`` of a slice-free gather; newaxis adds a unit axis and the block moves to the FRONT when separated by one."""
    kept = [d for d in dims if not is_newaxis(d)]
    trailing = max(0, source_rank - len(kept))
    runs = advanced_runs(dims)
    before = 0 if len(runs) > 1 else len(dims[: runs[0][0]])
    return kept, before, len(dims) - len(kept) + run_rank + trailing, trailing


def basic_axis_count(dims: Sequence[ast.expr]) -> int:
    """Result axes the slices and newaxes of a subscript add, one each."""
    return sum(1 for d in dims if isinstance(d, ast.Slice) or is_newaxis(d))


def name_of_subscript(node: ast.Subscript) -> str | None:
    """The name a subscript indexes, or None."""
    return node.value.id if isinstance(node.value, ast.Name) else None


def iter_var_name(axis: int) -> str:
    """Stable iter-var generator: ``si0``, ``si1``, ``si2``, ..."""
    return f"si{axis}"


#: Post-math-rename spellings of elementwise intrinsics the slice-to-scalar rewriter must
#: recognise (``np.atan2`` -> bare ``atan2``). Derived from the table, not restated.
LOWERED_ELEMENTWISE: set[str] = set(MATH_BUILTINS.values()) | {"max", "min"}


def np_func_name(func: ast.AST) -> str | None:
    """The elementwise function a call names, either spelling: ``np.maximum`` before lowering,
    a bare ``fmax`` after it. ``None`` when the callee is neither."""
    if isinstance(func, ast.Attribute) and is_numpy_module(func.value):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def binop(left: ast.expr, op: ast.operator, right: ast.expr) -> ast.BinOp:
    """The binary operation ``left op right``."""
    return ast.BinOp(left=left, op=op, right=right)


def gather_slice_offset(e: ast.Slice) -> ast.expr | None:
    """Source offset of result element 0 of a step-free slice, or None when strided/negative start cannot be expressed as ``offset + iter``."""
    if e.step is not None:
        return None
    if e.lower is None:
        return const_(0)
    lo = const_int(e.lower)
    if lo is not None:
        return None if lo < 0 else const_(lo)
    return None if isinstance(e.lower, ast.UnaryOp) and isinstance(e.lower.op, ast.USub) else e.lower


def shift_index(idx: ast.expr, offset: ast.expr) -> ast.expr:
    """``idx + offset``, or just ``idx`` when the offset is a literal zero."""
    if isinstance(offset, ast.Constant) and offset.value == 0:
        return idx
    return binop(idx, ast.Add(), copy.deepcopy(offset))


def rebases_onto_view_axis(view_slice: ast.Slice, use_slice: ast.Slice) -> bool:
    """Can ``use_slice`` be rebased onto view axis ``view_slice`` by :func:`compose_kept_axis`?
    Only when both run forward with no negative/end-relative bounds (clamping min not modelled).
    """
    if has_negative_step([view_slice, use_slice]):
        return False
    for bound in (use_slice.lower, use_slice.upper, use_slice.step):
        k = None if bound is None else const_int(bound)
        if k is not None and k < 0:
            return False
    return view_slice.upper is None or use_slice.upper is None


def view_scale(step: ast.expr | None, factor: ast.expr) -> ast.expr:
    """``step * factor``, or a bare copy of ``factor`` when ``step`` is the implicit 1."""
    if step is None or (isinstance(step, ast.Constant) and step.value == 1):
        return copy.deepcopy(factor)
    return ast.BinOp(left=copy.deepcopy(step), op=ast.Mult(), right=copy.deepcopy(factor))


def view_offset(start: ast.expr | None, step: ast.expr | None, index: ast.expr) -> ast.expr:
    """``start + step * index``, dropping the ``start`` term when it is the implicit 0."""
    scaled = view_scale(step, index)
    if start is None or (isinstance(start, ast.Constant) and start.value == 0):
        return scaled
    return ast.BinOp(left=copy.deepcopy(start), op=ast.Add(), right=scaled)


def compose_kept_axis(view_slice: ast.Slice, use_dim: ast.expr) -> ast.expr:
    """Compose one kept (Slice) view axis with a use-site slice
    (``(start+step*a):(start+step*b):(step*c)``) or scalar index (``start + step*j``).
    """
    vstart, vstop, vstep = view_slice.lower, view_slice.upper, view_slice.step
    if isinstance(use_dim, ast.Slice):
        ustart, ustop, ustep = use_dim.lower, use_dim.upper, use_dim.step
        new_lower = copy.deepcopy(vstart) if ustart is None else view_offset(vstart, vstep, ustart)
        new_upper = copy.deepcopy(vstop) if ustop is None else view_offset(vstart, vstep, ustop)
        new_step = copy.deepcopy(vstep) if ustep is None else view_scale(vstep, ustep)
        return ast.Slice(lower=new_lower, upper=new_upper, step=new_step)
    return view_offset(vstart, vstep, use_dim)


def has_negative_step(elts: Sequence[ast.expr]) -> bool:
    """True iff any Slice among ``elts`` carries a literal negative step (flips numpy default bounds,
    which the positive-stride algebra assumes). A symbolic step is never flagged.
    """
    return any(isinstance(e, ast.Slice) and step_is_negative(slice_step_any(e)) for e in elts)


def is_fancy_dim(e: ast.expr, array_shapes: dict[str, tuple[str, ...]]) -> bool:
    """``True`` for a subscript element that is an ADVANCED (gather) index rather than
    a basic scalar/slice one: an index-array Name, or a newaxis/Ellipsis."""
    if isinstance(e, ast.Slice):
        return False
    if is_newaxis(e):
        return True
    return isinstance(e, ast.Name) and e.id in array_shapes
