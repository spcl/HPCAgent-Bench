"""Axis permutations and gathers: transpose, swapaxes, moveaxis, expand_dims, squeeze, take, flip, roll."""

import ast
import copy
from collections.abc import Sequence

from hpcagent_bench.translators.numpyto_common.ast_build import name_
from hpcagent_bench.translators.numpyto_common.lib_nodes.call_args import (
    axis_kwarg,
    const_axis,
    const_permutation,
    kwarg_or_pos,
)
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import (
    const_,
    const_or_name,
    first_name,
    wrap_for_loops,
)
from hpcagent_bench.translators.numpyto_common.lib_nodes.reshape import expand_reshape

__all__ = [
    "expand_expand_dims",
    "expand_flip",
    "expand_moveaxis",
    "expand_roll",
    "expand_squeeze",
    "expand_swapaxes",
    "expand_take",
    "expand_transpose",
]


def expand_transpose(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``out = np.transpose(A[, axes])`` -> nested copy; any rank N>=1 with explicit perm tuple/list
    of int constants or reversed default.
    """
    a = first_name(args)
    if a is None:
        raise NotImplementedError("np.transpose needs Name first arg")
    if isinstance(target, ast.Name) and target.id == a.id:
        # ``tap = np.moveaxis(tap, -1, 1)`` writes back into the buffer it reads; per-element
        # lowering would overwrite source cells before they are read. Refuse.
        raise NotImplementedError(f"np.transpose permutes {a.id!r} into itself; give the result its own name")
    shape = shape_table.get(a.id)
    if not shape:
        raise NotImplementedError("np.transpose: source shape unknown")
    n_dim = len(shape)
    perm_arg = kwarg_or_pos(args, kwargs, 1, "axes")
    if perm_arg is not None:
        if not isinstance(perm_arg, (ast.Tuple, ast.List)):
            raise NotImplementedError("np.transpose: perm must be Tuple/List")
        perm = const_permutation(perm_arg, n_dim)
        if perm is None:
            raise NotImplementedError("np.transpose: perm size != ndim")
    else:
        perm = list(reversed(range(n_dim)))
    src_iters = [f"__t{i}" for i in range(n_dim)]
    # Output index in source axis order: out[src_iters[perm[0]], ..., src_iters[perm[-1]]]
    # i.e. axis ``i`` of out comes from source axis perm[i].
    out_slot_elts: list[ast.expr] = [name_(src_iters[p]) for p in perm]
    src_slot_elts: list[ast.expr] = [name_(v) for v in src_iters]
    if n_dim == 1:
        out_slot = out_slot_elts[0]
        src_slot = src_slot_elts[0]
    else:
        out_slot = ast.Tuple(elts=out_slot_elts, ctx=ast.Load())
        src_slot = ast.Tuple(elts=src_slot_elts, ctx=ast.Load())
    body: list[ast.stmt] = [
        ast.Assign(
            targets=[ast.Subscript(value=name_(target.id), slice=out_slot, ctx=ast.Store())],
            value=ast.Subscript(value=name_(a.id), slice=src_slot, ctx=ast.Load()),
        )
    ]
    return wrap_for_loops(src_iters, shape, body)


def expand_swapaxes(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``out = np.swapaxes(a, i, j)`` -> ``np.transpose(a, perm)`` with ``perm`` the
    identity permutation with axes ``i`` and ``j`` exchanged (constant int axes). Reuses
    the transpose loop-lowering, so no new machinery -- the ML attention Q/K axis swap."""
    a = first_name(args)
    if a is None or len(args) < 3:
        raise NotImplementedError("np.swapaxes needs (Name, int, int)")
    shape = shape_table.get(a.id)
    if not shape:
        raise NotImplementedError("np.swapaxes: source shape unknown")
    rank = len(shape)
    i, j = const_axis(args[1], rank), const_axis(args[2], rank)
    if i is None or j is None:
        raise NotImplementedError("np.swapaxes: axes must be constant ints in range")
    perm = list(range(rank))
    perm[i], perm[j] = perm[j], perm[i]
    perm_tuple = ast.Tuple(elts=[const_(p) for p in perm], ctx=ast.Load())
    return expand_transpose(target, [a, perm_tuple], shape_table)


def expand_moveaxis(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``out = np.moveaxis(a, source, destination)`` -> ``np.transpose(a, perm)`` with numpy's
    algorithm; constant int scalar source/destination only.
    """
    a = first_name(args)
    if a is None:
        raise NotImplementedError("np.moveaxis needs a Name first arg")
    shape = shape_table.get(a.id)
    if not shape:
        raise NotImplementedError("np.moveaxis: source shape unknown")
    rank = len(shape)
    src = const_axis(kwarg_or_pos(args, kwargs, 1, "source"), rank)
    dst = const_axis(kwarg_or_pos(args, kwargs, 2, "destination"), rank)
    if src is None or dst is None:
        raise NotImplementedError("np.moveaxis: source/destination must be constant ints in range")
    perm = [n for n in range(rank) if n != src]
    perm.insert(dst, src)
    perm_tuple = ast.Tuple(elts=[const_(p) for p in perm], ctx=ast.Load())
    return expand_transpose(target, [a, perm_tuple], shape_table)


def expand_expand_dims(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``out = np.expand_dims(a, axis)`` -> ``np.reshape(a, <a's shape with a size-1 axis
    inserted at axis>)`` -- a metadata view, lowered as the reshape flat-copy."""
    a = first_name(args)
    if a is None:
        raise NotImplementedError("np.expand_dims needs a Name first arg")
    shape = shape_table.get(a.id)
    if not shape:
        raise NotImplementedError("np.expand_dims: source shape unknown")
    axis = const_axis(kwarg_or_pos(args, kwargs, 1, "axis"), len(shape) + 1)
    if axis is None:
        raise NotImplementedError("np.expand_dims: axis must be a constant int in range")
    new = list(shape)
    new.insert(axis, "1")
    newshape = ast.Tuple(elts=[const_or_name(str(t)) for t in new], ctx=ast.Load())
    return expand_reshape(target, [a, newshape], shape_table)


def expand_squeeze(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``out = np.squeeze(a[, axis])`` -> ``np.reshape(a, <a's shape with the size-1
    axis / all size-1 axes dropped>)``. Without ``axis`` every unit dim is dropped; with
    ``axis`` that one axis (which must be size-1) is dropped."""
    a = first_name(args)
    if a is None:
        raise NotImplementedError("np.squeeze needs a Name first arg")
    shape = shape_table.get(a.id)
    if not shape:
        raise NotImplementedError("np.squeeze: source shape unknown")
    axis_node = kwarg_or_pos(args, kwargs, 1, "axis")
    if axis_node is not None:
        axis = const_axis(axis_node, len(shape))
        if axis is None or str(shape[axis]) != "1":
            raise NotImplementedError("np.squeeze: axis must be a constant size-1 dim")
        new = [t for k, t in enumerate(shape) if k != axis]
    else:
        new = [t for t in shape if str(t) != "1"]
    new = new or ["1"]  # a fully-squeezed array is scalar-like -> keep a (1,) buffer
    newshape = ast.Tuple(elts=[const_or_name(str(t)) for t in new], ctx=ast.Load())
    return expand_reshape(target, [a, newshape], shape_table)


def expand_take(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``np.take(a, idx[, axis=k])`` -> gather loop; with axis k index that axis by 1-D idx; without
    axis flat take requires 1-D source.
    """
    a = first_name(args)
    idx = args[1] if len(args) >= 2 else None
    if a is None or not isinstance(idx, ast.Name):
        raise NotImplementedError("np.take needs (Name a, Name idx)")
    a_shape, idx_shape = shape_table.get(a.id), shape_table.get(idx.id)
    if not a_shape or not idx_shape:
        raise NotImplementedError("np.take: source / index shape unknown")
    if len(idx_shape) != 1:
        raise NotImplementedError("np.take: index must be 1-D")
    axis_node = kwarg_or_pos(args, kwargs, 2, "axis")
    axis: int | None
    if axis_node is None:
        if len(a_shape) != 1:
            raise NotImplementedError("np.take without axis needs a 1-D source")
        axis = 0
    else:
        axis = const_axis(axis_node, len(a_shape))
        if axis is None:
            raise NotImplementedError("np.take: axis must be a constant int in range")
    out_shape = list(a_shape)
    out_shape[axis] = idx_shape[0]  # the gathered axis takes the index length
    iters = [f"__tk{i}" for i in range(len(out_shape))]
    src_index: list[ast.expr] = [name_(v) for v in iters]
    src_index[axis] = ast.Subscript(value=name_(idx.id), slice=name_(iters[axis]), ctx=ast.Load())
    out_slot = name_(iters[0]) if len(iters) == 1 else ast.Tuple(elts=[name_(v) for v in iters], ctx=ast.Load())
    src_slot = src_index[0] if len(src_index) == 1 else ast.Tuple(elts=src_index, ctx=ast.Load())
    body: list[ast.stmt] = [
        ast.Assign(
            targets=[ast.Subscript(value=name_(target.id), slice=out_slot, ctx=ast.Store())],
            value=ast.Subscript(value=name_(a.id), slice=src_slot, ctx=ast.Load()),
        )
    ]
    return wrap_for_loops(iters, out_shape, body)


def expand_flip(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``out = np.flip(A[, axis])`` -> reverse-order copy; without axis every axis reversed; flipped axes index ``extent - 1 - i``."""
    a = first_name(args)
    if a is None:
        raise NotImplementedError("np.flip needs Name arg")
    shape = shape_table.get(a.id)
    if not shape:
        raise NotImplementedError("np.flip: source shape unknown")
    rank = len(shape)
    axis_node = kwarg_or_pos(args, kwargs, 1, "axis")
    if axis_node is None:
        flipped = set(range(rank))
    else:
        ax = const_axis(axis_node, rank)
        if ax is None:
            raise NotImplementedError("np.flip: axis must be a constant int in range")
        flipped = {ax}
    iters = [f"__fl{d}" for d in range(rank)]
    src_elts: list[ast.expr] = []
    for d in range(rank):
        if d in flipped:
            ext = const_or_name(shape[d])
            src_elts.append(
                ast.BinOp(left=ast.BinOp(left=ext, op=ast.Sub(), right=const_(1)), op=ast.Sub(), right=name_(iters[d]))
            )
        else:
            src_elts.append(name_(iters[d]))
    out_slot = name_(iters[0]) if rank == 1 else ast.Tuple(elts=[name_(i) for i in iters], ctx=ast.Load())
    src_slot = src_elts[0] if rank == 1 else ast.Tuple(elts=src_elts, ctx=ast.Load())
    body: list[ast.stmt] = [
        ast.Assign(
            targets=[ast.Subscript(value=name_(target.id), slice=out_slot, ctx=ast.Store())],
            value=ast.Subscript(value=name_(a.id), slice=src_slot, ctx=ast.Load()),
        )
    ]
    return wrap_for_loops(iters, shape, body)


def expand_roll(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``np.roll(a, shift, axis)`` -> ``out[i] = a[(i - shift) % n]`` along the
    rolled axis (1-D, or N-D with an explicit axis)."""
    a = first_name(args)
    if len(args) < 2 or a is None:
        raise NotImplementedError("np.roll needs a bare-Name array and a shift")
    shift = args[1]
    shape = shape_table.get(a.id)
    if shape is None:
        raise NotImplementedError("np.roll: operand shape unknown")
    axis_node = args[2] if len(args) > 2 else axis_kwarg(kwargs)
    n = len(shape)
    if axis_node is None:
        if n != 1:
            raise NotImplementedError("np.roll over >1-D needs an explicit axis")
        axis = 0
    elif isinstance(axis_node, ast.Constant) and isinstance(axis_node.value, int):
        axis = axis_node.value % n
    else:
        raise NotImplementedError("np.roll axis must be a literal int")
    iters = [f"__rl{i}" for i in range(n)]
    extent = const_or_name(shape[axis])
    # roll shifts i to i+shift, so out[i] reads a[i-shift]; double mod keeps the index in
    # [0, ext) for negative shift too (C/Fortran ``%`` keeps dividend sign).
    src_axis = ast.BinOp(
        left=ast.BinOp(
            left=ast.BinOp(
                left=ast.BinOp(left=name_(iters[axis]), op=ast.Sub(), right=shift),
                op=ast.Mod(),
                right=copy.deepcopy(extent),
            ),
            op=ast.Add(),
            right=copy.deepcopy(extent),
        ),
        op=ast.Mod(),
        right=copy.deepcopy(extent),
    )
    src_elts: list[ast.expr] = [src_axis if i == axis else name_(iters[i]) for i in range(n)]
    dst_elts: list[ast.expr] = [name_(it) for it in iters]
    src_sl = src_elts[0] if n == 1 else ast.Tuple(elts=src_elts, ctx=ast.Load())
    dst_sl = dst_elts[0] if n == 1 else ast.Tuple(elts=dst_elts, ctx=ast.Load())
    body: list[ast.stmt] = [
        ast.Assign(
            targets=[ast.Subscript(value=name_(target.id), slice=dst_sl, ctx=ast.Store())],
            value=ast.Subscript(value=name_(a.id), slice=src_sl, ctx=ast.Load()),
        )
    ]
    return wrap_for_loops(iters, list(shape), body)
