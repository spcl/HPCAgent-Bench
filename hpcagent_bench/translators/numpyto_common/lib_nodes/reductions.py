"""Reductions: sum/max/min/mean/prod/any/all/count_nonzero/argmax/argmin/std/var, full or along axes."""

import ast
import copy
from collections.abc import Callable, Collection, Mapping, Sequence

from hpcagent_bench.translators.numpyto_common.ast_build import name_, range_for, store_
from hpcagent_bench.translators.numpyto_common.lib_nodes.call_args import (
    eval_axes,
    read_axis_keepdims,
    read_kwarg,
)
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import (
    const_,
    const_or_name,
    falsy,
    first_name,
    flat_index_,
    if_set,
    make_iter_name,
    resolve_shape,
    shape_total_product,
    truthy,
    wrap_for_loops,
)

__all__ = [
    "Lvalue",
    "OpFn",
    "PostFn",
    "UpdateFn",
    "divide_in_place",
    "expand_all",
    "expand_any",
    "expand_arg_reduction",
    "expand_argmax",
    "expand_argmin",
    "expand_axis_reduction",
    "expand_count_nonzero",
    "expand_max",
    "expand_mean",
    "expand_min",
    "expand_prod",
    "expand_std",
    "expand_sum",
    "expand_var",
    "expand_var_or_std",
    "full_reduction",
    "init_for",
    "nan_reduce_op",
    "normalized_axes",
    "reduction_elem_is_integer",
    "reduction_output_index",
    "reduction_output_refs",
    "reduction_source_index",
    "reduction_update",
    "refuse_dropped_reduction_kwargs",
    "refuse_unreadable_axis",
    "reject_zero_size_reduction",
]


def reduction_source_index(
    n_dim: int,
    axes: Collection[int],
    red_iter_map: Mapping[int, str],
    outer_iter_names: Sequence[str],
    reduced: Callable[[int], ast.expr] | None = None,
) -> list[ast.expr]:
    """Subscript entries reading a reduced operand: a reduced axis takes its reduction iterator (or
    ``reduced(axis)``), the rest take the outer iterators in order."""
    out: list[ast.expr] = []
    outer_pos = 0
    for k in range(n_dim):
        if k in axes:
            out.append(name_(red_iter_map[k]) if reduced is None else reduced(k))
        else:
            out.append(name_(outer_iter_names[outer_pos]))
            outer_pos += 1
    return out


def reduction_output_index(
    n_dim: int, axes: Collection[int], outer_iter_names: Sequence[str], keepdims: bool
) -> list[ast.expr]:
    """Subscript entries writing a reduction result: a reduced axis is dropped (index 0 under keepdims), the
    rest take the outer iterators in order."""
    out: list[ast.expr] = []
    outer_pos = 0
    for k in range(n_dim):
        if k in axes:
            if keepdims:
                out.append(const_(0))
        else:
            out.append(name_(outer_iter_names[outer_pos]))
            outer_pos += 1
    return out


#: What a reduction writes its result to: the bare target, or one element of it.
type Lvalue = ast.Name | ast.Subscript
type OpFn = Callable[[ast.expr, ast.expr], ast.expr]
type PostFn = Callable[[Lvalue, ast.expr], ast.stmt]
type UpdateFn = Callable[[Lvalue, ast.expr, ast.expr], ast.stmt]


def reduction_update(
    op_fn: OpFn | None, update_fn: UpdateFn | None, store: Lvalue, load: ast.expr, src: ast.expr
) -> ast.stmt:
    """One step of a reduction: ``update_fn``'s statement when given, else ``store = op_fn(load, src)``."""
    if update_fn is not None:
        return update_fn(store, load, src)
    if op_fn is None:
        raise ValueError("a reduction needs op_fn or update_fn")
    return ast.Assign(targets=[store], value=op_fn(load, src))


def divide_in_place(lvalue: Lvalue, divisor: ast.expr) -> ast.stmt:
    """``lvalue = lvalue / divisor`` (the mean's closing divide)."""
    if isinstance(lvalue, ast.Name):
        load: ast.expr = lvalue
    else:
        load = ast.Subscript(value=copy.deepcopy(lvalue.value), slice=copy.deepcopy(lvalue.slice), ctx=ast.Load())
    return ast.Assign(targets=[lvalue], value=ast.BinOp(left=load, op=ast.Div(), right=divisor))


def expand_axis_reduction(
    target: ast.Name,
    args: Sequence[ast.expr],
    kwargs: list[ast.keyword] | None,
    shape_table: dict[str, tuple[str, ...]],
    init: ast.expr,
    op_fn: OpFn | None,
    post_fn: PostFn | None = None,
    update_fn: UpdateFn | None = None,
) -> list[ast.stmt]:
    """Generic axis-aware reduction: non-reduction axes outside, reduction axis inside; writes
    through to ``out`` at kept axes (``out[..., 0, ...]`` when ``keepdims``). Full reduction
    (``axis=None``) walks all axes onto one scalar.

    :param post_fn: optional ``(target_lvalue, divisor) -> ast.stmt`` run after the loop (mean).
    :param update_fn: optional ``(store, load, src) -> ast.stmt`` overriding the default update
        (if-guarded boolean reductions, since C's bool-as-int is invalid in Fortran).
    A float sum accumulates in one chain matching source order: reassociation was rejected by
    polycc (POLYCC-008/009).
    """
    arr = first_name(args)
    if arr is None:
        raise NotImplementedError("reduction operand is not a bare Name")
    shape = resolve_shape(arr, shape_table)
    refuse_unreadable_axis(args)
    axes, keepdims = read_axis_keepdims(args, kwargs)
    n_dim = len(shape)

    # ``initial=`` seeds the reduction instead of the default identity/first element (max/min
    # are idempotent so re-including index 0 is harmless).
    initial = read_kwarg(kwargs, "initial")
    if initial is not None:
        init = initial

    refuse_dropped_reduction_kwargs(kwargs)
    if axes is None:
        return full_reduction(target, arr, shape, init, op_fn, post_fn, update_fn)
    axes_norm = normalized_axes(axes, n_dim)
    axes_set = set(axes_norm)
    # Outer iter names walk the kept axes (those NOT in axes_set);
    # one inner iter per reduction axis.
    kept_axes = [k for k in range(n_dim) if k not in axes_set]
    outer_iter_names = [make_iter_name("__ax", i) for i in range(len(kept_axes))]
    red_iter_names = [make_iter_name("__rd", i) for i in range(len(axes_norm))]
    red_iter_map = dict(zip(axes_norm, red_iter_names, strict=False))

    src_elts = reduction_source_index(n_dim, axes_set, red_iter_map, outer_iter_names)
    src_slot = src_elts[0] if n_dim == 1 else ast.Tuple(elts=src_elts, ctx=ast.Load())
    out_sub, out_load = reduction_output_refs(
        target, reduction_output_index(n_dim, axes_set, outer_iter_names, keepdims)
    )
    src_sub = ast.Subscript(value=name_(arr.id), slice=src_slot, ctx=ast.Load())
    # Init for axis-reductions: ``out[outer..] = init`` (or the
    # zero-th element of the reduction axes for max/min).
    init_node: ast.expr
    if isinstance(init, ast.Subscript):
        init_src_elts = reduction_source_index(n_dim, axes_set, {}, outer_iter_names, reduced=lambda k: const_(0))
        init_slot = init_src_elts[0] if n_dim == 1 else ast.Tuple(elts=init_src_elts, ctx=ast.Load())
        init_node = ast.Subscript(value=name_(arr.id), slice=init_slot, ctx=ast.Load())
    else:
        init_node = init
    init_stmt = ast.Assign(targets=[out_sub], value=init_node)
    update_stmt = reduction_update(op_fn, update_fn, out_sub, out_load, src_sub)
    # Inner loop nest over the reduction axes, deepest first.
    inner_stmts: list[ast.stmt] = [update_stmt]
    for ax, rn in zip(reversed(axes_norm), reversed(red_iter_names), strict=False):
        inner_stmts = [range_for(rn, [const_or_name(shape[ax])], inner_stmts)]
    if post_fn is not None:
        # Divisor for mean: product of the reduction-axis sizes.
        divisor = const_or_name(shape[axes_norm[0]])
        for ax in axes_norm[1:]:
            divisor = ast.BinOp(left=divisor, op=ast.Mult(), right=const_or_name(shape[ax]))
        inner_stmts.append(post_fn(out_sub, divisor))
    body = [init_stmt, *inner_stmts]
    bounds = tuple(shape[k] for k in kept_axes)
    if not bounds:
        # No kept axes (all reduced; equivalent to full reduction).
        return body
    return wrap_for_loops(outer_iter_names, bounds, body)


def refuse_unreadable_axis(args: Sequence[ast.expr]) -> None:
    """Here slot 1 REALLY is the axis (``np.sum(a, 1)``), unlike the shared reader's general case, so
    an unreadable one is refused rather than silently becoming a reduction over every axis."""
    if (len(args) >= 2 and not (isinstance(args[1], ast.Constant) and args[1].value is None)) and eval_axes(
        args[1]
    ) is None:
        raise NotImplementedError(
            f"axis {ast.unparse(args[1])!r} must be a compile-time integer or tuple of them (it selects the loop nest)"
        )


def refuse_dropped_reduction_kwargs(kwargs: list[ast.keyword] | None) -> None:
    """``where=`` and ``dtype=`` change which elements take part / the accumulator dtype; the reduction loop honours neither, so refuse rather than ignore."""
    for dropped in ("where", "dtype", "out"):
        if read_kwarg(kwargs, dropped) is not None:
            raise NotImplementedError(
                f"reduction {dropped}= is not lowered; it changes the result, so it cannot be dropped"
            )


def full_reduction(
    target: ast.Name,
    arr: ast.Name,
    shape: tuple[str, ...],
    init: ast.expr,
    op_fn: OpFn | None,
    post_fn: PostFn | None,
    update_fn: UpdateFn | None,
) -> list[ast.stmt]:
    """``axis=None``: every axis walked, one scalar written to ``target``."""
    n_dim = len(shape)
    iters = [make_iter_name("__r", i) for i in range(n_dim)]
    subscript = ast.Subscript(
        value=name_(arr.id),
        slice=(name_(iters[0]) if n_dim == 1 else ast.Tuple(elts=[name_(i) for i in iters], ctx=ast.Load())),
        ctx=ast.Load(),
    )
    target_load = name_(target.id)
    body = [reduction_update(op_fn, update_fn, target, target_load, subscript)]
    loops = wrap_for_loops(iters, shape, body)
    stmts: list[ast.stmt] = [ast.Assign(targets=[target], value=init_for(init, arr, n_dim))]
    stmts.extend(loops)
    if post_fn is not None:
        stmts.append(post_fn(target, shape_total_product(shape)))
    return stmts


def normalized_axes(axes: Sequence[int], n_dim: int) -> list[int]:
    """The reduced axes with negatives resolved mod ``n_dim``; out-of-range and duplicate axes are
    refused."""
    axes_norm: list[int] = []
    for a in axes:
        na = a + n_dim if a < 0 else a
        if na < 0 or na >= n_dim:
            raise NotImplementedError(f"axis {a} out of range for ndim {n_dim}")
        if na in axes_norm:
            raise NotImplementedError(f"duplicate axis {a} in reduction tuple")
        axes_norm.append(na)
    return axes_norm


def reduction_output_refs(target: ast.Name, out_elts: list[ast.expr]) -> tuple[Lvalue, ast.expr]:
    """The (store, load) references of the reduction result: the target itself when no axis is kept
    and keepdims is off (a scalar result), else the target subscripted at ``out_elts``."""
    if len(out_elts) == 0:
        return target, name_(target.id)
    if len(out_elts) == 1:
        return (
            ast.Subscript(value=name_(target.id), slice=out_elts[0], ctx=ast.Store()),
            ast.Subscript(value=name_(target.id), slice=out_elts[0], ctx=ast.Load()),
        )
    out_slot = ast.Tuple(elts=out_elts, ctx=ast.Load())
    return (
        ast.Subscript(value=name_(target.id), slice=out_slot, ctx=ast.Store()),
        ast.Subscript(value=name_(target.id), slice=out_slot, ctx=ast.Load()),
    )


def init_for(init: ast.expr, arr: ast.Name, n_dim: int) -> ast.expr:
    """Resolve init for full reduction: rewrite max/min first-element to
    a fully-zeroed subscript if needed."""
    if isinstance(init, ast.Subscript):
        # For full reduction we use arr[0, 0, ..., 0] as the init.
        if n_dim == 1:
            return ast.Subscript(value=name_(arr.id), slice=const_(0), ctx=ast.Load())
        return ast.Subscript(
            value=name_(arr.id), slice=ast.Tuple(elts=[const_(0)] * n_dim, ctx=ast.Load()), ctx=ast.Load()
        )
    return init


def reduction_elem_is_integer(args: Sequence[ast.expr], local_dtypes: dict[str, str] | None) -> bool:
    """True when the reduced array (first arg, a bare Name) is tagged an
    integer / boolean dtype -- numpy upcasts int8/16/32/bool to int64 for
    ``sum`` / ``prod``, so the accumulator must be an integer, not a float."""
    if not local_dtypes or not args or not isinstance(args[0], ast.Name):
        return False
    dt = local_dtypes.get(args[0].id)
    return dt is not None and dt.startswith(("int", "uint", "bool"))


def nan_reduce_op(cmp: type[ast.cmpop]) -> Callable[[ast.expr, ast.expr], ast.expr]:
    """Running max/min update propagating NaN: ``x if (x <cmp> acc or x != x) else acc``; once the
    accumulator is NaN it stays.
    """

    def f_(acc: ast.expr, x: ast.expr) -> ast.expr:
        return ast.IfExp(
            test=ast.BoolOp(
                op=ast.Or(),
                values=[
                    ast.Compare(left=copy.deepcopy(x), ops=[cmp()], comparators=[copy.deepcopy(acc)]),
                    ast.Compare(left=copy.deepcopy(x), ops=[ast.NotEq()], comparators=[copy.deepcopy(x)]),
                ],
            ),
            body=copy.deepcopy(x),
            orelse=copy.deepcopy(acc),
        )

    return f_


def expand_sum(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
    local_dtypes: dict[str, str] | None = None,
) -> list[ast.stmt]:
    """Expand ``np.sum`` into loops."""
    is_int = reduction_elem_is_integer(args, local_dtypes)
    if is_int and local_dtypes is not None and isinstance(target, ast.Name):
        local_dtypes[target.id] = "int64"
    return expand_axis_reduction(
        target,
        args,
        kwargs,
        shape_table,
        init=const_(0) if is_int else const_(0.0),
        op_fn=lambda acc, x: ast.BinOp(left=acc, op=ast.Add(), right=x),
    )


def expand_max(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """Expand ``np.max`` into loops; a zero-size reduction is refused."""
    arr = args[0]
    reject_zero_size_reduction(args, kwargs, shape_table)
    return expand_axis_reduction(
        target,
        args,
        kwargs,
        shape_table,
        init=ast.Subscript(value=arr, slice=const_(0), ctx=ast.Load()),
        op_fn=nan_reduce_op(ast.Gt),
    )


def expand_min(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """Expand ``np.min`` into loops; a zero-size reduction is refused."""
    arr = args[0]
    reject_zero_size_reduction(args, kwargs, shape_table)
    return expand_axis_reduction(
        target,
        args,
        kwargs,
        shape_table,
        init=ast.Subscript(value=arr, slice=const_(0), ctx=ast.Load()),
        op_fn=nan_reduce_op(ast.Lt),
    )


def reject_zero_size_reduction(
    args: Sequence[ast.expr], kwargs: list[ast.keyword] | None, shape_table: dict[str, tuple[str, ...]]
) -> None:
    """Refuse ``np.max``/``np.min`` over a statically zero-length axis (numpy raises; seed ``arr[...,
    0]`` would read OOB).
    """
    if not args or not isinstance(args[0], ast.Name):
        return
    shape = shape_table.get(args[0].id)
    if not shape:
        return
    n_dim = len(shape)
    axes = read_axis_keepdims(args, kwargs)[0]
    for ax in range(n_dim) if axes is None else normalized_axes(axes, n_dim):
        if str(shape[ax]) == "0":
            raise NotImplementedError("zero-size array to reduction which has no identity")


def expand_mean(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """Expand ``np.mean`` into loops, including the masked form ``np.mean(arr[mask])``."""
    # Special form ``np.mean(arr[mask])``, ``mask`` a same-length boolean array:
    # boolean fancy indexing produces a dynamic-length compacted view we don't
    # materialise, so emit a masked-sum + count loop directly.
    if (
        args
        and isinstance(args[0], ast.Subscript)
        and isinstance(args[0].value, ast.Name)
        and isinstance(args[0].slice, ast.Name)
    ):
        arr = args[0].value
        mask = args[0].slice
        a_shape = shape_table.get(arr.id)
        if a_shape and len(a_shape) == 1:
            n_ast = const_or_name(a_shape[0])
            iter_name = "__mn_i"
            sum_name = "__mn_sum"
            cnt_name = "__mn_cnt"
            body: list[ast.stmt] = [
                ast.If(
                    test=ast.Subscript(value=name_(mask.id), slice=name_(iter_name), ctx=ast.Load()),
                    body=[
                        ast.AugAssign(
                            target=store_(sum_name),
                            op=ast.Add(),
                            value=ast.Subscript(value=name_(arr.id), slice=name_(iter_name), ctx=ast.Load()),
                        ),
                        ast.AugAssign(target=store_(cnt_name), op=ast.Add(), value=const_(1)),
                    ],
                    orelse=[],
                ),
            ]
            return [
                ast.Assign(targets=[store_(sum_name)], value=const_(0.0)),
                ast.Assign(targets=[store_(cnt_name)], value=const_(0)),
                range_for(iter_name, [n_ast], body),
                ast.Assign(
                    targets=[store_(target.id)],
                    value=ast.BinOp(left=name_(sum_name), op=ast.Div(), right=name_(cnt_name)),
                ),
            ]
    return expand_axis_reduction(
        target,
        args,
        kwargs,
        shape_table,
        init=const_(0.0),
        op_fn=lambda acc, x: ast.BinOp(left=acc, op=ast.Add(), right=x),
        post_fn=divide_in_place,
    )


def expand_prod(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
    local_dtypes: dict[str, str] | None = None,
) -> list[ast.stmt]:
    """Expand ``np.prod`` into loops."""
    is_int = reduction_elem_is_integer(args, local_dtypes)
    if is_int and local_dtypes is not None and isinstance(target, ast.Name):
        local_dtypes[target.id] = "int64"
    return expand_axis_reduction(
        target,
        args,
        kwargs,
        shape_table,
        init=const_(1) if is_int else const_(1.0),
        op_fn=lambda acc, x: ast.BinOp(left=acc, op=ast.Mult(), right=x),
    )


def expand_any(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``s = np.any(A [, axis=k, keepdims=...])`` -- OR reduction. Init=0; each
    truthy element sets the (integer 0/1) accumulator to 1."""
    return expand_axis_reduction(
        target,
        args,
        kwargs,
        shape_table,
        init=const_(0),
        op_fn=None,
        update_fn=if_set(truthy, lambda load: const_(1)),
    )


def expand_all(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``s = np.all(A [, axis=k, keepdims=...])`` -- AND reduction. Init=1; each
    falsy element clears the (integer 0/1) accumulator to 0."""
    return expand_axis_reduction(
        target, args, kwargs, shape_table, init=const_(1), op_fn=None, update_fn=if_set(falsy, lambda load: const_(0))
    )


def expand_count_nonzero(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``s = np.count_nonzero(A [, axis=k, keepdims=...])`` -- count of non-zero
    elements. Init=0; each truthy element increments the integer accumulator."""
    return expand_axis_reduction(
        target,
        args,
        kwargs,
        shape_table,
        init=const_(0),
        op_fn=None,
        update_fn=if_set(truthy, lambda load: ast.BinOp(left=load, op=ast.Add(), right=const_(1))),
    )


def expand_argmax(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``i = np.argmax(A [, axis=k, keepdims=...])`` -- index of the maximum.
    Only ``axis=None`` (flat, scalar result) and ``axis=int`` are implemented;
    an axis tuple raises ``NotImplementedError`` (a reshape + flat argmax
    expresses it)."""
    return expand_arg_reduction(target, args, shape_table, kwargs, op="argmax")


def expand_argmin(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """Expand ``np.argmin`` into loops."""
    return expand_arg_reduction(target, args, shape_table, kwargs, op="argmin")


def expand_arg_reduction(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None,
    op: str,
) -> list[ast.stmt]:
    """``argmax``/``argmin`` scaffold supporting ``axis`` = None / int / tuple / list: None reduces
    to one flat index; int keeps other axes; tuple ravels the chosen axes in source order with a
    row-major flat index. ``keepdims=True`` adds size-1 axes at reduced positions.
    """
    a = first_name(args)
    if a is None:
        raise NotImplementedError(f"np.{op} needs Name first arg")
    reject_zero_size_reduction(args, kwargs, shape_table)
    shape = resolve_shape(a, shape_table)
    axes, keepdims = read_axis_keepdims(args, kwargs)
    n_dim = len(shape)
    cmp_op = ast.Gt() if op == "argmax" else ast.Lt()
    axes_norm = list(range(n_dim)) if axes is None else normalized_axes(axes, n_dim)
    axes_set = set(axes_norm)
    kept_axes = [k for k in range(n_dim) if k not in axes_set]
    outer_iter_names = [make_iter_name("__aax", i) for i in range(len(kept_axes))]
    red_iter_names = [make_iter_name("__ard", i) for i in range(len(axes_norm))]
    red_iter_map = dict(zip(axes_norm, red_iter_names, strict=False))
    src_elts = reduction_source_index(n_dim, axes_set, red_iter_map, outer_iter_names)
    src_slot = src_elts[0] if n_dim == 1 else ast.Tuple(elts=src_elts, ctx=ast.Load())
    src_sub = ast.Subscript(value=name_(a.id), slice=src_slot, ctx=ast.Load())
    out_elts = reduction_output_index(n_dim, axes_set, outer_iter_names, keepdims)
    # First-element init: reduction axes pinned at 0, kept axes at the outer iters.
    init_src_elts = reduction_source_index(n_dim, axes_set, {}, outer_iter_names, reduced=lambda k: const_(0))
    init_slot = init_src_elts[0] if n_dim == 1 else ast.Tuple(elts=init_src_elts, ctx=ast.Load())
    init_val = ast.Subscript(value=name_(a.id), slice=init_slot, ctx=ast.Load())
    out_sub, unused = reduction_output_refs(target, out_elts)
    # Name the running-best temp after its target so two argmax expansions with different
    # dtypes cannot collide and inherit each other's type.
    best_val = f"__ar_val_{target.id}" if isinstance(target, ast.Name) else "__ar_val"
    init_stmts: list[ast.stmt] = [
        ast.Assign(targets=[store_(best_val)], value=init_val),
        ast.Assign(targets=[out_sub], value=const_(0)),
    ]
    # Flat index across the reduction axes (in source order):
    #   ((red_iter[0] * shape[axis1]) + red_iter[1]) * shape[axis2] + red_iter[2] + ...
    flat_idx = flat_index_([red_iter_map[ax] for ax in axes_norm], tuple(shape[ax] for ax in axes_norm))
    # NaN semantics (numpy): argmax/argmin return the index of the FIRST NaN. Update rule
    # ``(best == best) and (src != src or src <cmp> best)`` locks at the first NaN; a NaN
    # ``src`` wins; element 0 NaN keeps index 0.
    best_not_nan = ast.Compare(left=name_(best_val), ops=[ast.Eq()], comparators=[name_(best_val)])
    src_is_nan = ast.Compare(left=copy.deepcopy(src_sub), ops=[ast.NotEq()], comparators=[copy.deepcopy(src_sub)])
    ordinary = ast.Compare(left=copy.deepcopy(src_sub), ops=[cmp_op], comparators=[name_(best_val)])
    update = ast.If(
        test=ast.BoolOp(op=ast.And(), values=[best_not_nan, ast.BoolOp(op=ast.Or(), values=[src_is_nan, ordinary])]),
        body=[
            ast.Assign(targets=[store_(best_val)], value=copy.deepcopy(src_sub)),
            ast.Assign(targets=[out_sub], value=flat_idx),
        ],
        orelse=[],
    )
    # Wrap the comparison in nested reduction loops, deepest first.
    inner_body: list[ast.stmt] = [update]
    for ax, rn in zip(reversed(axes_norm), reversed(red_iter_names), strict=False):
        inner_body = [range_for(rn, [const_or_name(shape[ax])], inner_body)]
    body_stmts = init_stmts + inner_body
    if not kept_axes:
        return body_stmts
    bounds = tuple(shape[k] for k in kept_axes)
    return wrap_for_loops(outer_iter_names, bounds, body_stmts)


def expand_std(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``s = np.std(A[, axis=k, keepdims=...])``: mean + sum of squared deviations + sqrt over the
    unified reduction scaffold (two :func:`expand_axis_reduction` calls, mean into target and
    deviations into scratch ``__sd``).
    """
    return expand_var_or_std(target, args, shape_table, kwargs, finish="sqrt")


def expand_var(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None = None,
) -> list[ast.stmt]:
    """``s = np.var(A [, axis=k, keepdims=...])`` -- mean + sum of
    squared deviations, no sqrt. Shares the scaffold with
    :func:`expand_std` (axis-tuple supported)."""
    return expand_var_or_std(target, args, shape_table, kwargs, finish="none")


def expand_var_or_std(
    target: ast.Name,
    args: Sequence[ast.expr],
    shape_table: dict[str, tuple[str, ...]],
    kwargs: list[ast.keyword] | None,
    finish: str,
) -> list[ast.stmt]:
    """Shared scaffold for ``np.var``/``np.std`` (optional sqrt) over the full axis=None/int/tuple/
    list and keepdims matrix: kept axes outside, each reduction axis inside, writing
    ``sqrt(sum_of_squared_dev / divisor)`` per kept position.
    """
    a = first_name(args)
    if a is None:
        raise NotImplementedError(f"np.{finish or 'var'} needs Name first arg")
    shape = resolve_shape(a, shape_table)
    axes, keepdims = read_axis_keepdims(args, kwargs)
    n_dim = len(shape)
    axes_norm = list(range(n_dim)) if axes is None else normalized_axes(axes, n_dim)
    axes_set = set(axes_norm)
    kept_axes = [k for k in range(n_dim) if k not in axes_set]

    # Step 1: compute the mean (axis-aware) into ``target``.
    mean_stmts = expand_axis_reduction(
        target,
        args,
        kwargs,
        shape_table,
        init=const_(0.0),
        op_fn=lambda acc, x: ast.BinOp(left=acc, op=ast.Add(), right=x),
        post_fn=divide_in_place,
    )

    # Accumulate squared deviations into ``__sd_acc`` then finalise ``out = __sd_acc / divisor``
    # (sqrt for std); the mean target stays alive through inner loops.
    outer_iter_names = [make_iter_name("__sax", i) for i in range(len(kept_axes))]
    red_iter_names = [make_iter_name("__srd", i) for i in range(len(axes_norm))]
    red_iter_map = dict(zip(axes_norm, red_iter_names, strict=False))

    src_elts = reduction_source_index(n_dim, axes_set, red_iter_map, outer_iter_names)
    src_slot = src_elts[0] if n_dim == 1 else ast.Tuple(elts=src_elts, ctx=ast.Load())
    out_elts = reduction_output_index(n_dim, axes_set, outer_iter_names, keepdims)
    is_scalar_target = len(out_elts) == 0
    if is_scalar_target:
        out_sub: ast.expr = target
        out_load: ast.expr = name_(target.id)
    elif len(out_elts) == 1:
        out_sub = ast.Subscript(value=name_(target.id), slice=out_elts[0], ctx=ast.Store())
        out_load = ast.Subscript(value=name_(target.id), slice=out_elts[0], ctx=ast.Load())
    else:
        slot = ast.Tuple(elts=out_elts, ctx=ast.Load())
        out_sub = ast.Subscript(value=name_(target.id), slice=slot, ctx=ast.Store())
        out_load = ast.Subscript(value=name_(target.id), slice=slot, ctx=ast.Load())
    src_sub = ast.Subscript(value=name_(a.id), slice=src_slot, ctx=ast.Load())
    sd_acc = "__sd_acc"
    diff = ast.BinOp(left=src_sub, op=ast.Sub(), right=out_load)
    sq = ast.BinOp(left=diff, op=ast.Mult(), right=diff)
    init_acc = ast.Assign(targets=[store_(sd_acc)], value=const_(0.0))
    add_acc = ast.AugAssign(target=store_(sd_acc), op=ast.Add(), value=sq)
    # Divisor is the product of reduction-axis sizes minus ``ddof`` for var/std; the mean
    # always divides by the full N.
    divisor: ast.expr = const_or_name(shape[axes_norm[0]])
    for ax in axes_norm[1:]:
        divisor = ast.BinOp(left=divisor, op=ast.Mult(), right=const_or_name(shape[ax]))
    ddof = read_kwarg(kwargs, "ddof")
    if ddof is not None and not (isinstance(ddof, ast.Constant) and ddof.value == 0):
        divisor = ast.BinOp(left=divisor, op=ast.Sub(), right=copy.deepcopy(ddof))
    finalize_value: ast.expr = ast.BinOp(left=name_(sd_acc), op=ast.Div(), right=divisor)
    if finish == "sqrt":
        finalize_value = ast.Call(func=name_("sqrt"), args=[finalize_value], keywords=[])
    finalize = ast.Assign(targets=[out_sub], value=finalize_value)
    # Wrap inner reduction iters around add_acc, deepest first.
    inner_body: list[ast.stmt] = [add_acc]
    for ax, rn in zip(reversed(axes_norm), reversed(red_iter_names), strict=False):
        inner_body = [range_for(rn, [const_or_name(shape[ax])], inner_body)]
    body_stmts = [init_acc, *inner_body, finalize]
    if is_scalar_target:
        return mean_stmts + body_stmts
    bounds = tuple(shape[k] for k in kept_axes)
    return mean_stmts + wrap_for_loops(outer_iter_names, bounds, body_stmts)
