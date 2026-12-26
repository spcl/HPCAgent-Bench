# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Boolean-mask stores and mask reductions."""

import ast
import copy
from collections.abc import Callable, Sequence

from hpcagent_bench.translators.numpyto_common.ast_build import map_blocks, name_, range_for, store_, walk_nodes
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc
from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import iter_extent_of
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import (
    const_,
    const_or_name,
    is_scalar_axis,
    wrap_for_loops,
)
from hpcagent_bench.translators.numpyto_common.lowering.indexing import has_negative_step, view_offset
from hpcagent_bench.translators.numpyto_common.lowering.slice_fusion import strided_trip_count
from hpcagent_bench.translators.numpyto_common.lowering.subscriptify import SubscriptifyNames

__all__ = [
    "BOOLEAN_NP_FUNCS",
    "BooleanMaskReductionRewriter",
    "BooleanMaskRewriter",
    "collect_bool_names",
    "is_bool_call",
    "is_bool_value",
    "mask_names_",
    "reads_before_rebind",
    "strip_mask_subscripts",
    "unwrap_cast",
]


class BooleanMaskRewriter(ast.NodeTransformer):
    """Lower ``arr[mask_expr] (=|op=) value`` into a per-element loop with a conditional guard.

    Recognises a Compare on the array, a BoolOp of comparisons, or a bare Name of a previously
    computed boolean array. The RHS is scalarised at the loop iters.
    """

    __slots__ = ("bool_names", "shape_table")

    def __init__(self, shape_table: dict[str, tuple[str, ...]], bool_names: set[str]) -> None:
        self.shape_table = shape_table
        #: Names :func:`collect_bool_names` proved boolean. A bare Name index is a mask ONLY if in
        #: here (shape equality cannot distinguish a mask from an index array whose shape matches).
        self.bool_names = bool_names

    def visit_Assign(self, node: ast.Assign) -> ast.AST | list[ast.stmt]:
        """Lower a masked assignment into a guarded loop."""
        self.generic_visit(node)
        return self.rewrite_(node.targets[0] if len(node.targets) == 1 else None, node.value, aug_op=None) or node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST | list[ast.stmt]:
        """Lower a masked augmented assignment into a guarded loop."""
        self.generic_visit(node)
        return self.rewrite_(node.target, node.value, aug_op=node.op) or node

    def rewrite_(self, target: ast.expr | None, value: ast.expr, aug_op: ast.operator | None) -> list[ast.stmt] | None:
        """The guarded loop of a store through a boolean mask, or None if ``target`` is not one."""
        if not isinstance(target, ast.Subscript) or not isinstance(target.value, ast.Name):
            return None
        arr_name = target.value.id
        shape = self.shape_table.get(arr_name)
        if not shape:
            return None
        mask_expr = target.slice
        #: Which of the target's axes the mask spans, or ``None`` for "all of them" (the whole-shape
        #: mask this rewriter started as). A PARTIAL mask selects a runtime number of positions
        #: along those axes.
        mask_axes = None
        if isinstance(mask_expr, ast.Tuple):
            found = self.axis_mask(mask_expr, shape, arr_name)
            if found is None:
                return None
            axis, mask_expr = found
            mask_axes = [axis]
        elif not self.is_mask_expr(mask_expr, shape, arr_name):
            lead = self.leading_mask_rank(mask_expr, shape, arr_name)
            if lead is None:
                return None
            mask_axes = list(range(lead))
        if mask_axes is not None and iter_extent_of(value, self.shape_table) is not None:
            # A masked axis selects a RUNTIME number of positions, so an array RHS would have to be
            # shaped like that selection, which this per-element nest cannot size. Only a scalar
            # broadcasts across it elementwise.
            return None
        iters = [f"__bm{i}" for i in range(len(shape))]
        idx = name_(iters[0]) if len(iters) == 1 else ast.Tuple(elts=[name_(i) for i in iters], ctx=ast.Load())
        mask_iters = iters if mask_axes is None else [iters[a] for a in mask_axes]
        mask_scalar = SubscriptifyNames(self.shape_table, mask_iters).visit(copy.deepcopy(mask_expr))
        # ``arr[mask_name]`` on the RHS reads a bool-masked slice in numpy, but
        # inside the guarded per-element body it reduces to ``arr[iters]`` --
        # keep the original ``mask_name`` only on the mask check itself.
        rhs_clean = strip_mask_subscripts(copy.deepcopy(value), mask_names=mask_names_(mask_expr), mask_expr=mask_expr)
        rhs_scalar = SubscriptifyNames(self.shape_table, iters).visit(rhs_clean)
        lhs_sub = ast.Subscript(value=name_(arr_name), slice=idx, ctx=ast.Store())
        inner: ast.stmt
        if aug_op is None:
            inner = ast.Assign(targets=[lhs_sub], value=rhs_scalar)
        else:
            inner = ast.AugAssign(target=lhs_sub, op=aug_op, value=rhs_scalar)
        guarded = ast.If(test=mask_scalar, body=[inner], orelse=[])
        return wrap_for_loops(iters, list(shape), [guarded])

    def axis_mask(self, tup: ast.Tuple, lhs_shape: tuple[str, ...], lhs_name: str) -> tuple[int, ast.expr] | None:
        """``A[:, mask] = v`` -- one mask position, every other axis a bare ``:``.

        Returns ``(axis, mask_expr)``, or ``None`` when the tuple is not that shape. The
        mask is checked against that ONE axis's extent, not the whole shape."""
        if len(tup.elts) != len(lhs_shape):
            return None
        found = None
        for k, e in enumerate(tup.elts):
            if isinstance(e, ast.Slice) and e.lower is None and e.upper is None and e.step is None:
                continue
            if found is not None or not self.is_mask_expr(e, (lhs_shape[k],), lhs_name):
                return None
            found = k
        if found is None:
            return None
        return found, tup.elts[found]

    def leading_mask_rank(self, expr: ast.expr, lhs_shape: tuple[str, ...], lhs_name: str) -> int | None:
        """``A[m] = v`` where ``m`` ranks below ``A``: numpy consumes the leading axes. Returns the
        mask's rank or ``None``.
        """
        for rank in range(1, len(lhs_shape)):
            if self.is_mask_expr(expr, tuple(lhs_shape[:rank]), lhs_name):
                return rank
        return None

    def is_mask_expr(self, expr: ast.expr, lhs_shape: tuple[str, ...], lhs_name: str) -> bool:
        """Return True when ``expr`` evaluates to a boolean array of
        ``lhs_shape``. Conservative: only the recognised shapes."""

        def array_shaped(e: ast.expr) -> bool:
            # A bare Name fast-path, then any array-valued EXPRESSION with the LHS rank is a valid
            # mask (``abs(Z) < horizon``, ``N_out == 0``).
            if isinstance(e, ast.Name):
                shape = self.shape_table.get(e.id)
                return bool(shape) and tuple(shape or ()) == tuple(lhs_shape)
            ext = iter_extent_of(e, self.shape_table)
            return ext is not None and len(ext) == len(lhs_shape)

        if isinstance(expr, ast.Compare):
            return any(array_shaped(op) for op in [expr.left, *expr.comparators])
        if isinstance(expr, ast.BoolOp):
            return all(self.is_mask_expr(v, lhs_shape, lhs_name) for v in expr.values)
        # ``&`` / ``|`` on boolean arrays are elementwise BitAnd / BitOr (numpy
        # spells logical array-ops this way): mandelbrot2's
        # ``N_out[(abs(Z) > horizon) & (N_out == 0)] = i + 1``.
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.BitAnd, ast.BitOr)):
            return self.is_mask_expr(expr.left, lhs_shape, lhs_name) and self.is_mask_expr(
                expr.right, lhs_shape, lhs_name
            )
        # ``~m`` / ``not m`` is the INVERTED mask -- still a mask over the same axis. Without this
        # ``A[:, ~m] = 0`` fell through to the integer-gather path, which rejects a boolean index.
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.Invert, ast.Not)):
            return self.is_mask_expr(expr.operand, lhs_shape, lhs_name)
        if isinstance(expr, ast.Name):
            if expr.id not in self.bool_names:
                return False
            shape = self.shape_table.get(expr.id)
            return bool(shape) and tuple(shape or ()) == tuple(lhs_shape)
        return False


def mask_names_(mask_expr: ast.expr) -> set[str]:
    """Return the bare Name references inside a boolean mask
    expression -- the candidates whose ``arr[name]`` reads should be
    treated as boolean-mask reductions in the RHS-cleanup pass."""
    out: set[str] = set()
    if isinstance(mask_expr, ast.Name):
        out.add(mask_expr.id)
    else:
        for sub in walk_nodes(mask_expr):
            if isinstance(sub, ast.Name):
                out.add(sub.id)
    return out


def strip_mask_subscripts(expr: ast.expr, mask_names: set[str], mask_expr: ast.expr | None = None) -> ast.expr:
    """Recursively strip ``arr[mask_name]`` to bare ``arr`` so the scalariser can index it at the
    iters (mask becomes an upstream guard). Also strips RHS ``arr[<same mask expr>]``.
    """
    mask_src = ast.unparse(mask_expr) if mask_expr is not None else None

    class Strip(ast.NodeTransformer):
        __slots__ = ()

        def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
            self.generic_visit(node)
            if isinstance(node.slice, ast.Name) and node.slice.id in mask_names:
                return node.value
            if (
                mask_src is not None
                and isinstance(node.slice, (ast.Compare, ast.BoolOp, ast.BinOp))
                and ast.unparse(node.slice) == mask_src
            ):
                return node.value
            return node

    out = Strip().visit(expr)
    ast.fix_missing_locations(out)
    return out


def collect_bool_names(tree: ast.AST, arrays: list[ArrayDesc]) -> set[str]:
    """Names known to hold a boolean array: only unambiguous boolean producers, iterated to a
    fixpoint (so ``m2 = m & other`` before nested ``m = a > c`` is handled).
    """
    bn: set[str] = {a.name for a in arrays if a.dtype in ("bool", "bool_")}
    bindings = [
        (node.targets[0].id, node.value)
        for node in walk_nodes(tree)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    ]
    size = -1
    while size != len(bn):
        size = len(bn)
        bn.update(name for name, value in bindings if is_bool_value(value, bn))
    return bn


#: ``np.<fn>`` calls whose result is boolean whatever their operands.
BOOLEAN_NP_FUNCS = frozenset(
    {
        "logical_and",
        "logical_or",
        "logical_not",
        "logical_xor",
        "isnan",
        "isinf",
        "isfinite",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "equal",
        "not_equal",
    }
)


def is_bool_value(e: ast.expr, bn: set[str]) -> bool:
    """``e`` is unambiguously boolean given the known boolean names ``bn``: a comparison, a boolean
    Name, ``~`` / ``& | ^`` over booleans, an index into a boolean array, or a boolean call."""
    if isinstance(e, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(e, ast.Name):
        return e.id in bn
    if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Invert):
        return is_bool_value(e.operand, bn)
    if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        return is_bool_value(e.left, bn) and is_bool_value(e.right, bn)
    # Indexing a boolean array yields booleans (``levelmask[band] | levelmask[band_next]``).
    if isinstance(e, ast.Subscript):
        return is_bool_value(e.value, bn)
    if isinstance(e, ast.Call):
        return is_bool_call(e, bn)
    return False


def is_bool_call(e: ast.Call, bn: set[str]) -> bool:
    """``any`` / ``all`` in either spelling; a copy of a boolean; a boolean ``np`` function; ``np.where``
    exactly when BOTH branches are boolean (it selects between them); an ``np`` constructor with
    ``dtype=bool``."""
    if isinstance(e.func, ast.Attribute) and e.func.attr in ("any", "all"):
        return True
    if isinstance(e.func, ast.Attribute) and e.func.attr == "copy":
        return is_bool_value(e.args[0] if e.args else e.func.value, bn)
    if not (isinstance(e.func, ast.Attribute) and is_numpy_module(e.func.value)):
        return False
    if e.func.attr in BOOLEAN_NP_FUNCS:
        return True
    if e.func.attr == "where" and len(e.args) == 3:
        return is_bool_value(e.args[1], bn) and is_bool_value(e.args[2], bn)
    if e.func.attr in ("zeros", "ones", "empty", "full", "zeros_like", "ones_like"):
        for kw in e.keywords:
            dv = kw.value
            if kw.arg == "dtype" and (
                (isinstance(dv, ast.Attribute) and dv.attr in ("bool_", "bool"))
                or (isinstance(dv, ast.Name) and dv.id == "bool")
            ):
                return True
    return False


def unwrap_cast(value: ast.expr) -> tuple[ast.expr, ast.expr | None]:
    """Split ``int(expr)`` / ``float(expr)`` into ``(expr, the cast callee)``; anything else keeps
    its cast slot empty. The cast has to survive a rewrite of ``expr``: dropping the ``int`` around
    a reduction would stop truncating."""
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in ("int", "float")
        and len(value.args) == 1
        and not value.keywords
    ):
        return value.args[0], value.func
    return value, None


def reads_before_rebind(stmts: Sequence[ast.stmt], name: str) -> bool:
    """Is ``name`` READ anywhere in ``stmts`` before a statement rebinds it?

    A read after the rebind sees a different value, so it does not keep the old binding alive.
    """
    for s in stmts:
        if any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == name for n in walk_nodes(s)):
            return True
        if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in s.targets):
            return False
    return False


class BooleanMaskReductionRewriter(ast.NodeTransformer):
    """Peephole: rewrite ``tmp = arr[mask]; X = np.<reduction>(tmp)`` (mean/sum/max/min) into one
    masked loop, avoiding the dynamic-length compacted view boolean fancy indexing would
    require. Mean tracks sum and count; max/min track the running extreme.
    """

    __slots__ = ("bool_names", "shape_table")

    def __init__(
        self, shape_table: dict[str, tuple[str, ...]] | None = None, bool_names: set[str] | None = None
    ) -> None:
        self.shape_table = shape_table or {}
        self.bool_names = bool_names or set()

    def walk_body(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        """Lower the masked reductions of a statement list."""
        out: list[ast.stmt] = []
        i = 0
        while i < len(stmts):
            stmt = stmts[i]
            # Inline single-statement form ``X = np.<reduction>(arr[mask])``: gate on a known-boolean
            # mask so an integer gather is left for the gather materialiser.
            inline = self.inline_masked_reduction(stmt)
            if inline is not None:
                arr, mask, op, tgt = inline
                if isinstance(tgt, ast.Name):
                    replacement = self.emit_masked(tgt.id, arr, mask, op)
                else:
                    scratch = f"__msk_res_{i}"
                    replacement = self.emit_masked(scratch, arr, mask, op)
                    if replacement is not None:
                        replacement = [*list(replacement), ast.Assign(targets=[tgt], value=name_(scratch))]
                        ast.fix_missing_locations(replacement[-1])
                if replacement is not None:
                    out.extend(replacement)
                    i += 1
                    continue
            # ``Name = arr[mask]`` then ``Name2 = np.<reduction>(Name)``, gated on a known-boolean mask
            # (an integer-index gather stays for the gather materialiser).
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Subscript)
                and isinstance(stmt.value.slice, ast.Name)
                and stmt.value.slice.id in self.bool_names
                and i + 1 < len(stmts)
            ):
                tmp_name = stmt.targets[0].id
                selected: str | ast.expr = (
                    stmt.value.value.id if isinstance(stmt.value.value, ast.Name) else stmt.value.value
                )
                mask = stmt.value.slice.id
                # A compacted select feeds as many reductions as follow it (vexx_k takes both the
                # min and the max of one masked table row), so consume the whole run of them.
                run: list[ast.stmt] = []
                j = i + 1
                while j < len(stmts):
                    consumer = self.consumer_op(stmts[j], tmp_name)
                    emitted = None if consumer is None else self.emit_consumer(stmts[j], selected, mask, consumer, j)
                    if emitted is None:
                        break
                    run.extend(emitted)
                    j += 1
                # The select itself is dropped, so any surviving read of it would dangle -- and a
                # compacted length is exactly what this pass exists to avoid materialising.
                if run and not reads_before_rebind(stmts[j:], tmp_name):
                    out.extend(run)
                    i = j
                    continue
            # Recurse into nested compound bodies.
            map_blocks(stmt, self.walk_body)
            out.append(stmt)
            i += 1
        return out

    def emit_consumer(self, stmt: ast.stmt, arr: str | ast.expr, mask: str, op: str, seq: int) -> list[ast.stmt] | None:
        """Emit one masked reduction for consumer ``stmt`` keeping its LHS/cast wrapper: a bare Name target
        computes directly; other forms compute into a scratch consumed by the original expression.
        """
        assert isinstance(stmt, ast.Assign)
        tgt = stmt.targets[0]
        unused, cast = unwrap_cast(stmt.value)
        if isinstance(tgt, ast.Name) and cast is None:
            return self.emit_masked(tgt.id, arr, mask, op)
        scratch = f"__msk_res_{seq}"
        emitted = self.emit_masked(scratch, arr, mask, op)
        if emitted is None:
            return None
        value: ast.expr = name_(scratch)
        if cast is not None:
            value = ast.Call(func=cast, args=[value], keywords=[])
        tail = ast.Assign(targets=[tgt], value=value)
        ast.fix_missing_locations(tail)
        return [*list(emitted), tail]

    def masked_source(self, arr: str | ast.expr, mask: str) -> tuple[Callable[[ast.expr], ast.expr], ast.expr] | None:
        """Element-load builder and iteration extent for a masked select's source, which is an array
        Name or a basic-indexed view with one kept axis (loads rebased ``start + step*i``). ``None``
        otherwise.
        """
        if isinstance(arr, str):
            shape = self.shape_table.get(arr) or self.shape_table.get(mask)
            n_expr = const_or_name(shape[0]) if shape else ast.Call(func=name_("len"), args=[name_(arr)], keywords=[])
            return (
                lambda idx: ast.Subscript(value=name_(arr), slice=idx, ctx=ast.Load()),
                n_expr,
            )
        if not (isinstance(arr, ast.Subscript) and isinstance(arr.value, ast.Name)):
            return None
        base_name = arr.value.id
        shape = self.shape_table.get(base_name)
        elts = list(arr.slice.elts) if isinstance(arr.slice, ast.Tuple) else [arr.slice]
        if not shape or len(elts) > len(shape):
            return None
        elts = [*elts, *(ast.Slice() for unused in range(len(shape) - len(elts)))]
        kept = [k for k, e in enumerate(elts) if isinstance(e, ast.Slice)]
        if len(kept) != 1 or has_negative_step(elts):
            return None
        if not all(isinstance(e, ast.Slice) or is_scalar_axis(e) for e in elts):
            return None
        axis = kept[0]
        view = elts[axis]
        if not isinstance(view, ast.Slice):
            return None
        upper = view.upper if view.upper is not None else const_or_name(shape[axis])
        n_expr = strided_trip_count(view.lower or const_(0), upper, view.step or 1)

        def load(idx: ast.expr) -> ast.expr:
            composed = [copy.deepcopy(e) for e in elts]
            composed[axis] = view_offset(view.lower, view.step, idx)
            return ast.Subscript(
                value=name_(base_name),
                slice=ast.Tuple(elts=composed, ctx=ast.Load()),
                ctx=ast.Load(),
            )

        return load, n_expr

    def inline_masked_reduction(self, stmt: ast.stmt) -> tuple[str, str, str, ast.Name | ast.Subscript] | None:
        """Detect ``X = np.<reduction>(arr[mask])`` / ``arr[mask].<reduction>()`` with known-boolean
        mask; returns ``(arr, mask, op, target)`` or None.
        """
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return None
        tgt = stmt.targets[0]
        if not isinstance(tgt, (ast.Name, ast.Subscript)):
            return None
        call = stmt.value
        if not isinstance(call, ast.Call):
            return None
        func = call.func
        sel: ast.expr | None = None
        op: str | None = None
        # Form ``np.<op>(arr[mask])``.
        if (
            isinstance(func, ast.Attribute)
            and is_numpy_module(func.value)
            and func.attr in {"mean", "sum", "max", "min"}
            and len(call.args) == 1
            and not call.keywords
        ):
            sel, op = call.args[0], func.attr
        # Form ``arr[mask].<op>()``.
        elif (
            isinstance(func, ast.Attribute)
            and func.attr in {"mean", "sum", "max", "min"}
            and not call.args
            and not call.keywords
        ):
            sel, op = func.value, func.attr
        if (
            op is not None
            and isinstance(sel, ast.Subscript)
            and isinstance(sel.value, ast.Name)
            and isinstance(sel.slice, ast.Name)
            and sel.slice.id in self.bool_names
        ):
            return sel.value.id, sel.slice.id, op, tgt
        return None

    def consumer_op(self, stmt: ast.stmt, expected_name: str) -> str | None:
        """Detect a reduction consumer of ``expected_name`` in ``stmt`` (bare Name, method form, or
        scalar Subscript form); returns op string and result Name, else None.
        """
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return None
        call, unused = unwrap_cast(stmt.value)
        if not isinstance(call, ast.Call):
            return None
        if not (
            (isinstance(call.args, list) and len(call.args) == 0)
            or (len(call.args) == 1 and isinstance(call.args[0], ast.Name) and call.args[0].id == expected_name)
        ):
            return None
        func = call.func
        # Form 1: np.<op>(...)
        if (
            isinstance(func, ast.Attribute)
            and is_numpy_module(func.value)
            and func.attr in {"mean", "sum", "max", "min"}
            and len(call.args) == 1
        ):
            return func.attr
        # Form 2: arr.<op>()
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == expected_name
            and func.attr in {"mean", "sum", "max", "min"}
            and len(call.args) == 0
        ):
            return func.attr
        return None

    def emit_masked(self, res_name: str, arr: str | ast.expr, mask: str, op: str) -> list[ast.stmt] | None:
        """The guarded loop that reduces ``arr`` under ``mask`` into ``res_name``, or None."""
        i_name = f"__msk_i_{res_name}"
        sum_name = f"__msk_acc_{res_name}"
        cnt_name = f"__msk_cnt_{res_name}"
        source = self.masked_source(arr, mask)
        if source is None:
            return None
        load, n_expr = source
        mask_load = ast.Subscript(value=name_(mask), slice=name_(i_name), ctx=ast.Load())
        arr_load = load(name_(i_name))
        out: list[ast.stmt] = []
        if op == "mean":
            out.append(ast.Assign(targets=[store_(sum_name)], value=ast.Constant(value=0.0)))
            out.append(ast.Assign(targets=[store_(cnt_name)], value=ast.Constant(value=0)))
            body: list[ast.stmt] = [
                ast.AugAssign(target=store_(sum_name), op=ast.Add(), value=arr_load),
                ast.AugAssign(target=store_(cnt_name), op=ast.Add(), value=ast.Constant(value=1)),
            ]
            out.append(range_for(i_name, [n_expr], [ast.If(test=mask_load, body=body, orelse=[])]))
            out.append(
                ast.Assign(
                    targets=[store_(res_name)],
                    value=ast.BinOp(
                        left=name_(sum_name),
                        op=ast.Div(),
                        right=name_(cnt_name),
                    ),
                )
            )
        elif op == "sum":
            out.append(ast.Assign(targets=[store_(res_name)], value=ast.Constant(value=0.0)))
            body = [ast.AugAssign(target=store_(res_name), op=ast.Add(), value=arr_load)]
            out.append(range_for(i_name, [n_expr], [ast.If(test=mask_load, body=body, orelse=[])]))
        elif op in {"max", "min"}:
            # The FIRST masked hit seeds the accumulator (a ``seen`` flag guards it); seeding from
            # ``arr[0]`` would be wrong when index 0 is masked out and more extreme.
            cmp = ast.Gt() if op == "max" else ast.Lt()
            out.append(ast.Assign(targets=[store_(res_name)], value=load(ast.Constant(value=0))))
            out.append(ast.Assign(targets=[store_(cnt_name)], value=ast.Constant(value=0)))
            update = ast.If(
                test=ast.BoolOp(
                    op=ast.Or(),
                    values=[
                        ast.Compare(
                            left=name_(cnt_name),
                            ops=[ast.Eq()],
                            comparators=[ast.Constant(value=0)],
                        ),
                        ast.Compare(left=copy.deepcopy(arr_load), ops=[cmp], comparators=[name_(res_name)]),
                    ],
                ),
                body=[ast.Assign(targets=[store_(res_name)], value=copy.deepcopy(arr_load))],
                orelse=[],
            )
            body = [update, ast.Assign(targets=[store_(cnt_name)], value=ast.Constant(value=1))]
            out.append(range_for(i_name, [n_expr], [ast.If(test=mask_load, body=body, orelse=[])]))
        else:
            return None
        for s in out:
            ast.fix_missing_locations(s)
        return out

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        """Lower the masked reductions of the function body."""
        node.body = self.walk_body(node.body)
        return node
