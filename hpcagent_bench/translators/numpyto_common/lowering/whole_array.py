# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole-array assignments between named arrays lowered to loop nests."""

import ast
import copy
from collections.abc import Sequence
from types import NotImplementedType
from typing import Any

from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_common import dtypes
from hpcagent_bench.translators.numpyto_common.ast_build import (
    name_,
    numpy_attribute,
    range_for,
    reads_any,
    store_,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module, numpy_call_attr
from hpcagent_bench.translators.numpyto_common.frontend import fold_shape_expr, substitute_inlined_scalar_defs
from hpcagent_bench.translators.numpyto_common.lib_nodes.constructors import MESHGRID_AXIS_KW, meshgrid_output
from hpcagent_bench.translators.numpyto_common.lib_nodes.dims import shape_exprs_equal
from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import (
    extent_is_scalar,
    is_integer_expr,
    iter_extent_of,
)
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import (
    const_,
    const_or_name,
    slice_axes,
    slice_step_any,
    wrap_for_loops,
)
from hpcagent_bench.translators.numpyto_common.lib_nodes.scalarize import scalarize_at_iters
from hpcagent_bench.translators.numpyto_common.lowering.complex import (
    ctor_complex_tag,
    dtype_carrying_operands,
    scalar_expr_complex,
)
from hpcagent_bench.translators.numpyto_common.lowering.overlap import (
    OVERLAP_TEMP_PREFIX,
    reads_a_stored_cell,
    staged_through_temp,
)
from hpcagent_bench.translators.numpyto_common.lowering.shape_harvest import is_scalar_helper_call
from hpcagent_bench.translators.numpyto_common.lowering.shape_reads import is_newaxis
from hpcagent_bench.translators.numpyto_common.lowering.slice_scalarize import SliceToScalarRewriter
from hpcagent_bench.translators.numpyto_common.lowering.subscriptify import SubscriptifyNames
from hpcagent_bench.translators.numpyto_common.lowering.views import (
    is_rank_preserving_slice_view,
    refuse_scalarising_a_contraction,
)
from hpcagent_bench.translators.numpyto_common.subscripts import is_full_slice

__all__ = [
    "UNCHANGED",
    "IndexArraysAtIter",
    "Lowered",
    "WholeArrayAssignRewriter",
    "bare_index_arrays",
    "has_index_array",
    "is_bool_expr",
    "is_constructor_call",
    "is_plain_unit_slice",
    "ix_call_args",
    "nest_at_iters",
    "normalise_shape",
    "np_func_call",
]


def is_constructor_call(node: ast.Call) -> bool:
    """True for allocation constructors (zeros/empty/ones/full and _like) whose semantics is allocation, not elementwise ops."""
    if not (isinstance(node.func, ast.Attribute) and is_numpy_module(node.func.value)):
        return False
    return node.func.attr in {
        "zeros",
        "empty",
        "ones",
        "full",
        "ndarray",
        "zeros_like",
        "empty_like",
        "ones_like",
        "full_like",
        "linspace",
        "arange",
        "eye",
        "identity",
        "mgrid",
        # Shape-changing ops: NOT elementwise. The dedicated
        # ``expand_reshape / expand_repeat / expand_transpose``
        # paths handle these via the LibNodeRewriter.
        "reshape",
        "repeat",
        "transpose",
    }


def normalise_shape(shape: tuple[str, ...]) -> tuple[str, ...]:
    """Normalise shape tokens for structural comparison: re-parse compound tokens and unparse so
    wrapper parens compare equal, then fold literal chains (:func:`fold_shape_expr`) so equal
    extents like ``hi - lo`` and ``hi + 1 - (lo + 1)`` match.
    """
    out = []
    for tok in shape:
        try:
            if tok and not str(tok).isdigit() and not str(tok).isidentifier():
                parsed = ast.parse(str(tok), mode="eval").body
                out.append(fold_shape_expr(ast.unparse(parsed)))
                continue
        except (SyntaxError, ValueError):
            pass
        out.append(str(tok))
    return tuple(out)


def is_bool_expr(node: ast.expr, local_dtypes: dict[str, str]) -> bool:
    """True when ``node`` evaluates to boolean: comparison, and/or/not, bitwise &|^ of booleans, or reference to a boolean-typed array."""
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        return is_bool_expr(node.left, local_dtypes) and is_bool_expr(node.right, local_dtypes)
    # ``~x`` inverts a boolean MASK (logical negation) when x is boolean; on an
    # integer operand it is bitwise NOT and stays integer.
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        return is_bool_expr(node.operand, local_dtypes)
    if isinstance(node, ast.Name):
        return local_dtypes.get(node.id) in ("bool", "bool_")
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name):
            return local_dtypes.get(node.value.id) in ("bool", "bool_")
        # A broadcast-reshaped comparison is still boolean. Deliberately narrow: a chained
        # subscript of a bool array is left alone (cloudsc int-as-bool locals use ``INT()``).
        return bool(isinstance(node.value, (ast.Compare, ast.BoolOp)))
    return False


def has_index_array(node: ast.Subscript, shape_table: dict[str, tuple[str, ...]]) -> bool:
    """True when a Subscript uses at least one integer index-ARRAY index
    (advanced indexing) -- ``u2[q, r, s]`` with q/r/s in the shape table, or
    ``A[B[i]]``. Distinguishes a fancy gather (whole-array-expandable) from a
    plain slice / scalar read."""
    if not isinstance(node, ast.Subscript):
        return False
    sl = node.slice
    elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
    for e in elts:
        if isinstance(e, ast.Name) and e.id in shape_table:
            return True
        if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and e.value.id in shape_table:
            return True
    return False


def np_func_call(value: ast.expr, name: str) -> ast.Call | None:
    """Return ``value`` when it is ``np.<name>(...)`` / ``numpy.<name>(...)``,
    else ``None`` -- used to recognise ``np.ix_`` / ``np.meshgrid`` calls."""
    return value if isinstance(value, ast.Call) and numpy_call_attr(value) == name else None


def ix_call_args(value: ast.expr) -> list[ast.expr] | None:
    """The open-mesh index arrays of an ``np.ix_(a, b, c)`` call, else ``None``."""
    call = np_func_call(value, "ix_")
    return list(call.args) if call is not None else None


#: Returned by a :class:`WholeArrayAssignRewriter` lowering step that does not apply to the
#: statement (``None`` would delete it).
UNCHANGED = NotImplemented

#: A lowering step's answer: the replacement statement(s), None to delete the statement, or
#: :data:`UNCHANGED`.
type Lowered = ast.AST | list[ast.stmt] | NotImplementedType | None


class WholeArrayAssignRewriter(ast.NodeTransformer):
    """Turn whole-array Assign/AugAssign between named arrays into per-element loops
    (``x1 += __mm1`` -> loop), since emitters would render pointer arithmetic.
    """

    __slots__ = (
        "_input_keys",
        "_ix_ctr",
        "_ix_grids",
        "_known_arrays",
        "_norm_memo",
        "_reassign_shapes",
        "_scalar_defs",
        "_scatter_ctr",
        "alias_locals",
        "local_dtypes",
        "scalar_helpers",
        "shape_table",
    )

    def __init__(
        self,
        shape_table: dict[str, Any],
        real_arrays: set[str] | None = None,
        local_dtypes: dict[str, str] | None = None,
        scalar_defs: dict[str, str] | None = None,
        scalar_helpers: set[str] | None = None,
    ) -> None:
        # We mutate ``shape_table`` to track Name aliases per Assign in
        # source order. Use a local copy so the caller's table is not
        # repeatedly clobbered when an alias gets reassigned.
        self.shape_table = dict(shape_table)
        #: Keys present at entry; anything added (meshgrid outputs, broadcast locals) is a new
        #: local whose shape the later slice-fusion pass needs (:attr:`discovered_shapes`).
        self._input_keys = set(shape_table)
        #: Kernel helpers emitted as by-value scalar functions -- see :func:`is_scalar_helper_call`.
        self.scalar_helpers: set[str] = set(scalar_helpers or ())
        #: Shared dtype tag table. Alias / BinOp expansions propagate
        #: dtype here so the emitter sees the right C type for a
        #: complex-RHS local that was never directly declared.
        self.local_dtypes: dict[str, str] = local_dtypes if local_dtypes is not None else {}
        #: New local array names introduced by alias propagation
        #: (``x = __cb2`` where ``x`` wasn't previously an array) --
        #: emitter must declare them as stack arrays.
        self.alias_locals: dict[str, tuple[str, ...]] = {}
        #: Scalar-dim definitions, for shape comparison only (inlined locals vs declared extents
        #: otherwise never compare equal as text).
        self._scalar_defs: dict[str, str] = dict(scalar_defs or {})
        self._norm_memo: dict[tuple[str, ...], tuple[str, ...]] = {}
        #: Monotonic id for the buffered fancy ``A[idx] += rhs`` snapshot temps.
        self._scatter_ctr = 0
        #: Monotonic id for the temps an overlapping RHS is staged through (see :mod:`.overlap`).
        self.overlap_ctr = 0
        #: Per-name list of shapes recorded in source order, one per reassignment expanded by the
        #: whole-array rewriter; consumed by the source-order shape resolver.
        self._reassign_shapes: dict[str, list[tuple[str, ...]]] = {}
        # Names that existed as declared kernel arrays before aliases/hoist temps; an alias LHS
        # not in this set is registered as a fresh local for the emitter.
        self._known_arrays = set(real_arrays) if real_arrays else set(shape_table.keys())
        #: ``grid = np.ix_(a, b, c)`` bindings: grid name -> the open-mesh index
        #: arrays, resolved at each ``A[grid]`` gather / ``A[grid] (+)= rhs``
        #: scatter use site (numpy advanced open-mesh indexing).
        self._ix_grids: dict[str, list[ast.expr]] = {}
        #: Monotonic id for open-mesh (``np.ix_``) gather / scatter loop iters.
        self._ix_ctr = 0

    @property
    def discovered_shapes(self) -> dict[str, tuple[str, ...]]:
        """Shapes inferred for locals the caller's table did not know (meshgrid outputs, broadcast locals like ``gsq``), merged back for the slice-fusion scalarizer."""
        return {k: tuple(v) for k, v in self.shape_table.items() if k not in self._input_keys and v}

    def expand_(
        self,
        target: ast.Name,
        value: ast.expr,
        op: ast.operator | None = None,
    ) -> list[ast.stmt]:
        """The per-element loop nest of a whole-array assignment to ``target``; empty if it does not apply."""
        shape = self.shape_table.get(target.id)
        if not shape:
            return []
        # A matmul the hoister declined would be scalarised here into an elementwise product of its
        # operands at the target's indices: refused, as slice fusion refuses it.
        refuse_scalarising_a_contraction(value)
        iters = [f"__w{i}" for i in range(len(shape))]
        idx = name_(iters[0]) if len(iters) == 1 else ast.Tuple(elts=[name_(i) for i in iters], ctx=ast.Load())
        lhs_sub = ast.Subscript(value=name_(target.id), slice=idx, ctx=ast.Store())
        # A slice-/newaxis-bearing RHS has no Name to subscriptify: scalarise its operands against
        # the nest first (fresh full-extent local, all axes full slices from 0).
        rhs = copy.deepcopy(value)
        if any(isinstance(n, ast.Slice) or is_newaxis(n) for n in walk_nodes(rhs)):
            iter_nodes = [name_(i) for i in iters]
            full_dims = [ast.Slice(lower=None, upper=None, step=None) for unused in iters]
            zero_ranges = [(const_(0), const_(0)) for unused in iters]
            rewriter = SliceToScalarRewriter(self.shape_table, iter_nodes, zero_ranges, target.id, full_dims)
            rhs = rewriter.visit(rhs)
            # Run ``maybe_subscriptify`` at the TOP level only: ``SubscriptifyNames`` would rewrite
            # bases of already-scalarised subscripts and chain subscripts wrongly.
            rhs = rewriter.maybe_subscriptify(rhs)
        else:
            # Replace any Name(value) whose shape matches with a per-element
            # subscript; scalars pass through.
            rhs = SubscriptifyNames(self.shape_table, iters).visit(rhs)
        body: list[ast.stmt]
        loops = [(i, const_(0), const_or_name(str(b))) for i, b in zip(iters, shape, strict=True)]
        if reads_a_stored_cell(target.id, [name_(i) for i in iters], rhs, loops):
            # ``u = u[perm]`` / ``u = u[::-1]``: numpy builds the whole RHS before it rebinds, so the
            # RHS is evaluated into a temp first instead of read back from cells already stored.
            self.overlap_ctr += 1
            temp = f"{OVERLAP_TEMP_PREFIX}w{self.overlap_ctr}"
            self.shape_table[temp] = tuple(shape)
            if target.id in self.local_dtypes:
                self.local_dtypes[temp] = self.local_dtypes[target.id]
            out = staged_through_temp(lhs_sub, rhs, op, loops, temp)
        else:
            if op is None:
                body = [ast.Assign(targets=[lhs_sub], value=rhs)]
            else:
                body = [ast.AugAssign(target=lhs_sub, op=op, value=rhs)]
            out = wrap_for_loops(iters, shape, body)
        # Prepend a ``Name = __hpcagent_bench_zeros__("__reassign__", self_ref)`` marker so
        # ``ResolveArrShape`` sees the LHS's THEN-current shape (no-op at emit). The sentinel
        # tells the emitter not to re-zero: a reassignment is fully overwritten by the loop,
        # and zeroing would corrupt self-referential reassignments like ``p = r + beta * (p - omega * v)``.
        # ``self_ref`` also forbids a deferred-malloc emitter from reallocating a symbolically sized
        # buffer whose old values are read.
        if op is None:
            self_ref = any(isinstance(n, ast.Name) and n.id == target.id for n in walk_nodes(value))
            marker = ast.Assign(
                targets=[store_(target.id)],
                value=ast.Call(
                    func=name_("__hpcagent_bench_zeros__"),
                    args=[
                        ast.Constant(value="__reassign__"),
                        ast.Constant(value=self_ref),
                    ],
                    keywords=[],
                ),
            )
            self._reassign_shapes.setdefault(target.id, []).append(tuple(shape))
            out = [marker, *out]
        return out

    def expand_partial(self, target: ast.Subscript, value: ast.Name) -> list[ast.stmt]:
        """Lower ``A[i] = B`` (partial subscript LHS, whole-array RHS of residual shape) into a copy
        loop over trailing dims; otherwise the emitter renders a pointer store.
        """
        if not isinstance(target.value, ast.Name):
            return []
        name = target.value.id
        shape = self.shape_table.get(name)
        if not shape:
            return []
        sl = target.slice
        given = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
        if any(isinstance(g, ast.Slice) for g in given):
            return []  # a Slice index is whole-array, handled elsewhere
        k = len(given)
        if k >= len(shape):
            return []  # fully indexed -> a scalar store, not a row copy
        remaining = shape[k:]
        rhs_shape = self.shape_table.get(value.id)
        if not rhs_shape or len(rhs_shape) != len(remaining):
            return []
        iters = [f"__w{i}" for i in range(len(remaining))]
        full_idx = list(given) + [name_(i) for i in iters]
        lhs_sub = ast.Subscript(value=name_(name), slice=ast.Tuple(elts=full_idx, ctx=ast.Load()), ctx=ast.Store())
        rhs = SubscriptifyNames(self.shape_table, iters).visit(copy.deepcopy(value))
        return wrap_for_loops(iters, remaining, [ast.Assign(targets=[lhs_sub], value=rhs)])

    def buffered_scatter(
        self,
        name: str,
        lhs: ast.Subscript,
        lhs_slice: ast.expr,
        rhs: ast.expr,
        op: ast.operator,
        iters: list[str],
        bounds: Sequence[ast.expr],
    ) -> list[ast.stmt]:
        """numpy fancy ``A[idx] (op)= rhs``: gather the OLD values into a snapshot, then store."""

        def loop_(body_stmt: ast.stmt) -> ast.stmt:
            return nest_at_iters(body_stmt, iters, bounds)

        # numpy fancy ``A[idx] += rhs`` is BUFFERED: reads old A[idx], applies op, scatters back
        # last-write-wins on duplicate indices (NOT accumulate; that is ``np.add.at``). Snapshot
        # old values into a rank-1 local of A's dtype before storing.
        gname = f"__scg{self._scatter_ctr}"
        self._scatter_ctr += 1
        # What numpy buffers is the whole written PLANE, so the snapshot carries one axis per
        # result iter -- a ``:`` beside the index array (lulesh's ``normal[:, corners, 0] +=``)
        # makes that a rank-2 read, and a rank-1 vector would fold the slice axis away.
        self.alias_locals[gname] = tuple(ast.unparse(b) for b in bounds)
        if name in self.local_dtypes:
            self.local_dtypes[gname] = self.local_dtypes[name]

        def g_index() -> ast.expr:
            names: list[ast.expr] = [name_(i) for i in iters]
            return names[0] if len(names) == 1 else ast.Tuple(elts=names, ctx=ast.Load())

        g_store = ast.Subscript(value=name_(gname), slice=g_index(), ctx=ast.Store())
        g_load = ast.Subscript(value=name_(gname), slice=g_index(), ctx=ast.Load())
        a_load = ast.Subscript(value=name_(name), slice=copy.deepcopy(lhs_slice), ctx=ast.Load())
        gather = loop_(ast.Assign(targets=[g_store], value=a_load))
        store = loop_(ast.Assign(targets=[copy.deepcopy(lhs)], value=ast.BinOp(left=g_load, op=op, right=rhs)))
        return [gather, store]

    def scatter_plan(
        self,
        lead: Sequence[ast.expr],
        name: str,
        slice_axes: list[int],
        carriers: list[int],
        idx_names: OrderedSet[str],
        extent: str,
        rhs_carries_index: bool,
    ) -> tuple[list[ast.expr], list[tuple[str, ast.expr]]]:
        """The fancy store's LHS subscript entries and its ``(iter, bound)`` loops in numpy RESULT-axis
        order. Sliced axes get their own ``__scs<n>`` loop; index arrays share ``__sc0``, opened by a
        position carrying one. If the RHS carries the index array too, the shared iter leads.
        """
        it = "__sc0"
        new_lead: list[ast.expr] = []
        plan: list[tuple[str, ast.expr]] = []
        n_sliced = 0
        for k, e in enumerate(lead):
            if k in slice_axes and isinstance(e, ast.Slice):
                ivar = f"__scs{n_sliced}"
                n_sliced += 1
                hi = e.upper if e.upper is not None else const_or_name(self.shape_table[name][k])
                bound = hi if e.lower is None else ast.BinOp(left=hi, op=ast.Sub(), right=copy.deepcopy(e.lower))
                pos: ast.expr = name_(ivar)
                if e.lower is not None:
                    pos = ast.BinOp(left=pos, op=ast.Add(), right=copy.deepcopy(e.lower))
                new_lead.append(pos)
                plan.append((ivar, bound))
            else:
                new_lead.append(IndexArraysAtIter(idx_names, it).visit(copy.deepcopy(e)))
                if k in carriers and it not in [i for i, unused in plan]:
                    plan.insert(0 if rhs_carries_index else len(plan), (it, const_or_name(extent)))
        return new_lead, plan

    def expand_fancy_scatter_store(
        self, target: ast.Subscript, value: ast.expr, op: ast.operator | None
    ) -> list[ast.stmt]:
        """Lower a fancy-index scatter store ``A[idx, c] (op)= rhs`` whose leading components contain
        one index array (or an expression over it) and whose rest are scalars, into
        ``for k: A[idx[k], ...] (op)= rhs[k]``.

        Equal-length 1-D index arrays iterate elementwise together, so a repeated index array or the
        same array inside an arithmetic expression shares one loop iterator per occurrence position.
        The index array length gives the trip count; the RHS is scalarised at the loop iter. A sliced
        axis beside an index array gets its own loop over that slice's extent; iters follow numpy's
        RESULT order (single advanced group moved to the front after a preceding ``:``). Two advanced
        positions (broadcast together) or a strided/negative-bound slice are refused.
        """
        if not isinstance(target.value, ast.Name):
            return []
        name = target.value.id
        if name not in self.shape_table:
            return []
        lead = list(target.slice.elts) if isinstance(target.slice, ast.Tuple) else [target.slice]
        slice_axes = [k for k, e in enumerate(lead) if isinstance(e, ast.Slice)]
        if any(isinstance(e, ast.Slice) and not is_plain_unit_slice(e) for e in lead):
            return []
        if slice_axes and len(self.shape_table.get(name, ())) < len(lead):
            return []  # a lead longer than the target's rank is not a subscript this can size
        idx_names = bare_index_arrays(lead, name, self.shape_table)
        if not idx_names:
            return []
        carriers = [k for k, e in enumerate(lead) if reads_any(e, idx_names)]
        if slice_axes and len(carriers) != 1:
            # Two advanced positions broadcast into ONE result axis block; this loop gives each its
            # own iter, which is a different (wrong) pairing.
            return []
        extents = {self.shape_table[n][0] for n in idx_names}
        if len(extents) != 1:
            return []  # disagreeing lengths -- not one broadcastable iteration plane
        idx_name0 = next(iter(idx_names))
        # A gather needs integer indices: a boolean array here is a MASK, and unknown dtype is
        # unsafe; require integer so ``out[flags.astype(bool)] = 0`` cannot scatter through 0/1.
        for idx_name in idx_names:
            if not dtypes.is_integer(self.local_dtypes.get(idx_name, "")):
                raise NotImplementedError(
                    f"{ast.unparse(target)}: index array {idx_name!r} is not a known integer "
                    f"dtype; a boolean here is a MASK, not a gather"
                )
        extent = self.shape_table[idx_name0][0]
        it = "__sc0"
        rhs_carries_index = reads_any(value, idx_names)
        new_lead, plan = self.scatter_plan(lead, name, slice_axes, carriers, idx_names, extent, rhs_carries_index)
        iters = [i for i, unused in plan]
        bounds = [b for unused, b in plan]
        lhs_slice = new_lead[0] if len(new_lead) == 1 else ast.Tuple(elts=new_lead, ctx=ast.Load())
        lhs = ast.Subscript(value=name_(name), slice=lhs_slice, ctx=ast.Store())
        # The RHS reads the same index arrays at the same iter; substituting first prevents an
        # index expression reaching emit as bare pointer arithmetic.
        rhs = SubscriptifyNames(self.shape_table, iters).visit(
            IndexArraysAtIter(idx_names, it).visit(copy.deepcopy(value))
        )

        if op is None:
            # Plain fancy store ``A[idx, c] = rhs`` -- a single per-element loop.
            # Sequential last-write-wins on a repeated index equals numpy's
            # buffered fancy assignment, so no snapshot is needed.
            out: list[ast.stmt] = [nest_at_iters(ast.Assign(targets=[lhs], value=rhs), iters, bounds)]
        else:
            out = self.buffered_scatter(name, lhs, lhs_slice, rhs, op, iters, bounds)
        for s in out:
            ast.fix_missing_locations(s)
        return out

    def resolve_ix_operands(self, sub: ast.Subscript) -> list[ast.expr] | None:
        """The open-mesh index arrays of a ``A[grid]`` / ``A[np.ix_(...)]``
        subscript -- resolving a bound ``grid = np.ix_(...)`` (recorded in
        :attr:`_ix_grids`) or an inline call -- else ``None``."""
        idx = sub.slice
        if isinstance(idx, ast.Name) and idx.id in self._ix_grids:
            return self._ix_grids[idx.id]
        return ix_call_args(idx)

    def ix_dims(self, ops: Sequence[ast.expr]) -> list[ast.expr] | None:
        """Per-operand length for a list of 1-D index arrays (the open-mesh /
        meshgrid axis extents), or ``None`` when any operand's shape is unknown
        or not rank-1."""
        dims: list[ast.expr] = []
        for op in ops:
            ext = iter_extent_of(op, self.shape_table)
            if ext is None or len(ext) != 1:
                return None
            dims.append(ext[0])
        return dims

    def empty_alloc(self, name: str, dims: Sequence[ast.expr]) -> ast.Assign:
        """``name = np.empty((d0, d1, ...))`` marker so the zeros harvest declares
        the fresh gather / meshgrid output; its element type rides on
        :attr:`local_dtypes`."""
        shape_tuple = ast.Tuple(elts=[copy.deepcopy(d) for d in dims], ctx=ast.Load())
        return ast.Assign(
            targets=[store_(name)],
            value=ast.Call(
                func=numpy_attribute("empty"),
                args=[shape_tuple],
                keywords=[],
            ),
        )

    def ix_iters(self, prefix: str, k: int) -> list[str]:
        """``k`` fresh open-mesh iterator names."""
        self._ix_ctr += 1
        return [f"{prefix}{self._ix_ctr}_{d}" for d in range(k)]

    def expand_ix_gather(self, target: ast.Name, arr: ast.Name, ops: Sequence[ast.expr]) -> list[ast.stmt] | None:
        """``vloc = A[np.ix_(a, b, c)]`` -> ``vloc[i,j,k] = A[a[i], b[j], c[k]]``.

        The result has shape ``(len(a), len(b), len(c))`` (open-mesh gather);
        ``A`` is read at the Cartesian product of the index arrays."""
        dims = self.ix_dims(ops)
        if dims is None:
            return None
        k = len(ops)
        iters = self.ix_iters("__ixg", k)
        read = [
            scalarize_at_iters(copy.deepcopy(op), [name_(it)], self.shape_table)
            for op, it in zip(ops, iters, strict=False)
        ]
        read_slot = read[0] if k == 1 else ast.Tuple(elts=read, ctx=ast.Load())
        src = ast.Subscript(value=name_(arr.id), slice=read_slot, ctx=ast.Load())
        out_slot = name_(iters[0]) if k == 1 else ast.Tuple(elts=[name_(it) for it in iters], ctx=ast.Load())
        store = ast.Subscript(value=name_(target.id), slice=out_slot, ctx=ast.Store())
        body: list[ast.stmt] = [ast.Assign(targets=[store], value=src)]
        for it, dim in zip(reversed(iters), reversed(dims), strict=False):
            body = [range_for(it, [copy.deepcopy(dim)], body)]
        self.shape_table[target.id] = tuple(ast.unparse(d) for d in dims)
        dt = self.local_dtypes.get(arr.id)
        if dt is not None:
            self.local_dtypes[target.id] = dt
        out: list[ast.stmt] = [self.empty_alloc(target.id, dims), *body]
        for s in out:
            ast.fix_missing_locations(s)
        return out

    def expand_ix_scatter(
        self, arr: ast.Name, ops: Sequence[ast.expr], value: ast.expr, op: ast.operator | None
    ) -> list[ast.stmt] | None:
        """``A[np.ix_(a, b, c)] (op)= rhs`` -> nested loops over the index Cartesian product; distinct
        per-axis arrays so plain accumulate matches numpy's buffered update.
        """
        dims = self.ix_dims(ops)
        if dims is None:
            return None
        k = len(ops)
        iters = self.ix_iters("__ixs", k)
        lhs_idx = [
            scalarize_at_iters(copy.deepcopy(o), [name_(it)], self.shape_table)
            for o, it in zip(ops, iters, strict=False)
        ]
        lhs_slot = lhs_idx[0] if k == 1 else ast.Tuple(elts=lhs_idx, ctx=ast.Load())
        lhs = ast.Subscript(value=name_(arr.id), slice=lhs_slot, ctx=ast.Store())
        rhs = SubscriptifyNames(self.shape_table, iters).visit(copy.deepcopy(value))
        stmt: ast.stmt = (
            ast.Assign(targets=[lhs], value=rhs) if op is None else ast.AugAssign(target=lhs, op=op, value=rhs)
        )
        body: list[ast.stmt] = [stmt]
        for it, dim in zip(reversed(iters), reversed(dims), strict=False):
            body = [range_for(it, [copy.deepcopy(dim)], body)]
        for s in body:
            ast.fix_missing_locations(s)
        return body

    def expand_meshgrid_unpack(self, target: ast.Tuple, value: ast.expr) -> list[ast.stmt] | None:
        """``g0, ..., g_{k-1} = np.meshgrid(...)`` -> per-output fresh local + broadcast copy loop via :func:`expand_meshgrid`."""
        call = np_func_call(value, "meshgrid")
        if call is None:
            return None
        names = [e.id for e in target.elts if isinstance(e, ast.Name)]
        if len(names) != len(target.elts):
            return None
        args = list(call.args)
        if not args or len(args) != len(names):
            return None
        in_dims = self.ix_dims(args)
        if in_dims is None:
            return None
        indexing = "xy"
        for kw in call.keywords:
            if kw.arg == "indexing" and isinstance(kw.value, ast.Constant):
                indexing = str(kw.value.value)
        if indexing not in ("ij", "xy"):
            return None
        k = len(args)
        # perm maps an output axis to the input axis whose length it takes: a
        # single 0<->1 swap for 'xy', identity for 'ij'.
        perm = list(range(k))
        if indexing == "xy" and k >= 2:
            perm[0], perm[1] = 1, 0
        out_dims = [in_dims[perm[p]] for p in range(k)]
        out_shape_tokens = tuple(ast.unparse(d) for d in out_dims)
        out_stmts: list[ast.stmt] = []
        for d, gname in enumerate(names):
            # Output d carries input d's element type (numpy meshgrid preserves
            # per-input dtype); shape follows the indexing convention.
            arg_d = args[d]
            if isinstance(arg_d, ast.Name):
                dt = self.local_dtypes.get(arg_d.id)
                if dt is not None:
                    self.local_dtypes[gname] = dt
            self.shape_table[gname] = out_shape_tokens
            kwargs = [
                ast.keyword(arg="indexing", value=ast.Constant(value=indexing)),
                ast.keyword(arg=MESHGRID_AXIS_KW, value=ast.Constant(value=d)),
            ]
            loops = meshgrid_output(store_(gname), [copy.deepcopy(a) for a in args], self.shape_table, kwargs)
            out_stmts.append(self.empty_alloc(gname, out_dims))
            out_stmts.extend(loops)
        for s in out_stmts:
            ast.fix_missing_locations(s)
        return out_stmts

    def visit_Assign(self, node: ast.Assign) -> ast.AST | list[ast.stmt] | None:
        """Lower a whole-array assignment into per-element loops."""
        self.generic_visit(node)
        if len(node.targets) != 1:
            return node
        self.refuse_boolean_gather(node.value)
        target = node.targets[0]
        # ``g0, g1, ... = np.meshgrid(a0, a1, ..., indexing=...)`` multi-output
        # tuple unpack -> one broadcast-copy loop nest per output.
        if isinstance(target, ast.Tuple):
            meshed = self.expand_meshgrid_unpack(target, node.value)
            if meshed is not None:
                return meshed
            return node
        lowered = self.lower_indexed_forms(node, target)
        if not isinstance(lowered, NotImplementedType):
            return lowered
        self.refresh_reassigned_shape(node, target)
        lowered = self.lower_subscript_stores(node, target)
        if not isinstance(lowered, NotImplementedType):
            return lowered
        self.track_alias_and_dtype(node, target)
        self.infer_whole_array_result(node, target)
        lowered = self.lower_whole_array_name(node, target)
        return node if isinstance(lowered, NotImplementedType) else lowered

    def lower_indexed_forms(self, node: ast.Assign, target: ast.expr) -> Lowered:
        """Open-mesh ``np.ix_`` bindings (dropped: None), gathers and scatter stores, then fancy-index
        scatter stores; :data:`UNCHANGED` when none applies."""
        # ``grid = np.ix_(a, b, c)`` open-mesh index binding: record the operands
        # and drop the statement (resolved at each ``A[grid]`` use site below).
        if isinstance(target, ast.Name):
            ix_ops = ix_call_args(node.value)
            if ix_ops is not None:
                self._ix_grids[target.id] = ix_ops
                return None
        # ``vloc = A[grid]`` (or ``A[np.ix_(...)]``) open-mesh GATHER.
        if (
            isinstance(target, ast.Name)
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
        ):
            ops = self.resolve_ix_operands(node.value)
            if ops is not None:
                gathered = self.expand_ix_gather(target, node.value.value, ops)
                if gathered is not None:
                    return gathered
        # ``A[grid] = rhs`` open-mesh scatter store (plain, no accumulate).
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            ops = self.resolve_ix_operands(target)
            if ops is not None:
                scattered = self.expand_ix_scatter(target.value, ops, node.value, None)
                if scattered is not None:
                    return scattered
        # Fancy-index scatter store ``A[idx, c] = rhs`` (idx an index array):
        # a per-element loop. Runs first so the sliced-RHS form the emitter
        # rejects (vexx ``tg[nl, 0] = psi[:, i]``) is lowered here.
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            scattered = self.expand_fancy_scatter_store(target, node.value, None)
            if scattered:
                return scattered
        return UNCHANGED

    def refresh_reassigned_shape(self, node: ast.Assign, target: ast.expr) -> None:
        """Per-statement shape of a reassigned local, so a later statement sees its current shape."""
        # Per-statement shape table update for reassigned locals, so resnet's ``x = (padded - mean)
        # / ...`` does not see x's final harvest shape and skip expansion.
        if (
            isinstance(target, ast.Name)
            and isinstance(node.value, (ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Call))
            and not (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "__hpcagent_bench_zeros__"
            )
        ):
            ext = (
                None
                if is_scalar_helper_call(node.value, self.scalar_helpers)
                else iter_extent_of(node.value, self.shape_table)
            )
            # All-size-1 broadcast -> a scalar local, not a ``T x[1]`` array (see extent_is_scalar).
            if ext is not None and not extent_is_scalar(ext):
                self.shape_table[target.id] = tuple(ast.unparse(e) for e in ext)

    def lower_subscript_stores(self, node: ast.Assign, target: ast.expr) -> Lowered:
        """Whole-array (``C[:] = expr``) and partial-subscript (``A[i] = B``, ``A[b] = expr``) stores as
        per-element loops; :data:`UNCHANGED` when none applies."""
        # ``C[:] = expr`` on a multi-D array means whole-array elementwise
        # assignment in numpy; lower to a per-element loop that walks the
        # full extent and subscripts every Name expression on the RHS.
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id in self.shape_table
            and is_full_slice(target.slice)
        ):
            # Skip constructor-style calls (repeat/reshape/transpose/mgrid/zeros): they are not
            # shape-preserving elementwise ops and per-element lowering is nonsense.
            if isinstance(node.value, ast.Call) and is_constructor_call(node.value):
                return node
            name = target.value.id
            expanded = self.expand_(store_(name), node.value, None)
            if expanded:
                return expanded
        # ``A[i] = B``: partial-subscript LHS row assigned a whole array (e.g. hoisted argmax
        # RHS) -> per-element copy over trailing dims.
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id in self.shape_table
            and not isinstance(target.slice, ast.Slice)
            and isinstance(node.value, ast.Name)
            and node.value.id in self.shape_table
        ):
            expanded = self.expand_partial(target, node.value)
            if expanded:
                return expanded
        # ``A[b] = <Nd slice/BinOp expression>``: partial-subscript LHS (plain scalar leading
        # index) assigned a whole expression of the residual shape. Lead must be plain scalars
        # (no index arrays) and RHS broadcast extent must match the residual rank.
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id in self.shape_table
            and not isinstance(target.slice, ast.Slice)
            and isinstance(node.value, (ast.BinOp, ast.UnaryOp, ast.IfExp))
        ):
            shape = self.shape_table.get(target.value.id)
            lead = list(target.slice.elts) if isinstance(target.slice, ast.Tuple) else [target.slice]
            if (
                shape
                and not any(isinstance(e, ast.Slice) for e in lead)
                and not any(isinstance(e, ast.Name) and self.shape_table.get(e.id) for e in lead)
            ):
                n_trailing = len(shape) - len(lead)
                rhs_ext = iter_extent_of(node.value, self.shape_table)
                if n_trailing > 0 and rhs_ext is not None and len(rhs_ext) == n_trailing:
                    expanded = self.expand_partial_subscript(target, node.value, None)
                    if expanded:
                        return expanded
        return UNCHANGED

    def track_alias_and_dtype(self, node: ast.Assign, target: ast.expr) -> None:
        """Name = Name aliases in source order, and the dtype a Name target inherits from its RHS."""
        # Track ``Name = Name`` aliases in source order so a reassigned x gets the shape of the
        # RHS that preceded each use; record fresh locals for declaration.
        if isinstance(target, ast.Name) and isinstance(node.value, ast.Name) and node.value.id in self.shape_table:
            rhs_shape = self.shape_table[node.value.id]
            self.shape_table[target.id] = rhs_shape
            if target.id not in self._known_arrays:
                self.alias_locals[target.id] = tuple(rhs_shape)
            # Carry the RHS's dtype tag (notably ``complex128``) to
            # the LHS so a ``tmp = __cb3`` alias of a complex temp
            # keeps the complex tag for the C/C++ declaration.
            rhs_dt = self.local_dtypes.get(node.value.id)
            if rhs_dt and target.id not in self.local_dtypes:
                self.local_dtypes[target.id] = rhs_dt
        # ``z = arr[...]`` -- scalar local taking its dtype from a
        # known-dtype array. Lets ``abs(z)`` on a complex-array element
        # route through the ``cabs`` complex-intrinsic path.
        if (
            isinstance(target, ast.Name)
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
            and target.id not in self.local_dtypes
        ):
            src_dt = self.local_dtypes.get(node.value.value.id)
            if src_dt is not None:
                self.local_dtypes[target.id] = src_dt
        # ``X = np.zeros/ones/empty/eye(shape, Y.dtype | np.complexNN)`` -- a fresh
        # complex work array (the eigh reduction's L / Li / C / V). The shape is
        # tracked elsewhere; here we tag the complex element type.
        if isinstance(target, ast.Name) and target.id not in self.local_dtypes and isinstance(node.value, ast.Call):
            ctag = ctor_complex_tag(node.value, self.local_dtypes)
            if ctag is not None:
                self.local_dtypes[target.id] = ctag
        self.inherit_value_preserving_dtype(node, target)
        # Scalar complex arithmetic on a Name (``ephi = apq / m``) needs its own complex tag
        # (the array-BinOp branch only fires for array expressions).
        if (
            isinstance(target, ast.Name)
            and target.id not in self.local_dtypes
            and isinstance(node.value, (ast.BinOp, ast.UnaryOp))
            and scalar_expr_complex(node.value, self.local_dtypes)
        ):
            self.local_dtypes[target.id] = "complex128"

    def inherit_value_preserving_dtype(self, node: ast.Assign, target: ast.expr) -> None:
        """A complex dtype carried through a call that rearranges or selects values without changing
        what a value IS."""
        # ``X = Y.copy()`` / ``np.copy(Y)`` / ``np.ascontiguousarray(Y)`` and value-rearranging
        # ``np.transpose``/``np.conj``/``np.where`` inherit the source's (complex) dtype;
        # untyped reads as real and ``RealConjDropper`` would drop their ``conj``.
        if (
            isinstance(target, ast.Name)
            and target.id not in self.local_dtypes
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
        ):
            f = node.value.func
            args = node.value.args
            dt = None
            for src in dtype_carrying_operands(node.value):
                dt = self.local_dtypes.get(src)
                if dt:
                    break
            if dt is None and f.attr == "where" and len(args) == 3:
                # Either arm decides it: numpy promotes, so one complex arm makes the result complex.
                for arm in args[1:]:
                    arm_dt = self.local_dtypes.get(arm.id) if isinstance(arm, ast.Name) else None
                    if arm_dt and arm_dt.startswith("complex"):
                        dt = arm_dt
                        break
            if dt and dt.startswith("complex"):
                self.local_dtypes[target.id] = dt

    def infer_whole_array_result(self, node: ast.Assign, target: ast.expr) -> None:
        """Shape and dtype of a Name bound to a whole-array expression."""
        # ``x = BinOp(array, array)``: infer x's shape from the broadcast extent of the RHS and
        # treat as whole-array assignment; purely scalar RHS (``iter_extent_of`` gives None) is not
        # misclassified.
        if isinstance(target, ast.Name) and isinstance(
            node.value, (ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Compare, ast.BoolOp)
        ):
            ext = iter_extent_of(node.value, self.shape_table)
            # An all-size-1 broadcast is a SCALAR, not a size-1 array: numpyto reads size-1 arrays
            # elementwise, so registering it as an array desyncs scalar and array uses.
            if ext is not None and not extent_is_scalar(ext):
                rhs_widest = tuple(ast.unparse(e) for e in ext)
                # Propagate inferred shape to the LHS so downstream
                # uses pick it up; declare as a fresh local if new.
                self.shape_table[target.id] = rhs_widest
                if target.id not in self._known_arrays:
                    self.alias_locals[target.id] = tuple(rhs_widest)
                # Whole-array boolean expression (Compare/BoolOp/not/bitwise of bools) yields a boolean
                # array; type it so backends declare bool/logical rather than real.
                if is_bool_expr(node.value, self.local_dtypes) and target.id not in self.local_dtypes:
                    self.local_dtypes[target.id] = "bool_"
                # Complex-dtype propagation for BinOp/UnaryOp RHS: a complex literal or complex-tagged
                # Name promotes the LHS to ``complex128``. By the expression's OPERANDS, not ast.walk,
                # so ``np.abs(v)`` stays real.
                if target.id not in self.local_dtypes:
                    if scalar_expr_complex(node.value, self.local_dtypes):
                        self.local_dtypes[target.id] = "complex128"
                    # Integer whole-array result (``q = j % nx``) stays integer so index arrays derived from
                    # arange keep their dtype.
                    elif isinstance(node.value, ast.BinOp) and is_integer_expr(
                        node.value, self.local_dtypes, set(self.shape_table)
                    ):
                        self.local_dtypes[target.id] = "int64"

    def lower_whole_array_name(self, node: ast.Assign, target: ast.expr) -> Lowered:
        """A Name of known shape assigned a same-shape array expression, lowered per element;
        :data:`UNCHANGED` when it is not."""
        if isinstance(target, ast.Name) and target.id in self.shape_table:
            if isinstance(node.value, ast.Name) and self.shape_table.get(node.value.id) == self.shape_table[target.id]:
                expanded = self.expand_(target, node.value, None)
                if expanded:
                    return expanded
            # Whole-array BinOp/UnaryOp/IfExp/Call RHS: lower to a per-element loop, rewriting array
            # references via ``SubscriptifyNames``. ``Call`` covers math-renamed elementwise calls.
            elif isinstance(
                node.value, (ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Call, ast.Subscript, ast.Compare, ast.BoolOp)
            ):
                # Skip constructor calls (zeros/empty etc.): not shape-preserving elementwise ops.
                if isinstance(node.value, ast.Call) and is_constructor_call(node.value):
                    return node
                # A bare-Subscript RHS is handled here ONLY when it is a fancy gather (index array, extent
                # equals LHS); plain slice/scalar reads have their own handling.
                if isinstance(node.value, ast.Subscript):
                    # A basic-slice view used bare has no subscript for ``fold_slice_view_aliases`` to compose
                    # into, so materialise the crop here; otherwise it emits a whole-array slice.
                    if is_rank_preserving_slice_view(node.value, self.shape_table, len(self.shape_table[target.id])):
                        expanded = self.expand_(target, node.value, None)
                        if expanded:
                            return expanded
                    if not has_index_array(node.value, self.shape_table):
                        return node
                    # Fancy gather ``pos_nb = pos[nb]``: expand directly since the harvest already registered
                    # the result extent; ``rhs_is_whole_array`` would mis-reject the index array as an operand.
                    expanded = self.expand_(target, node.value, None)
                    if expanded:
                        return expanded
                    return node
                # Only attempt if every array-valued subexpression has
                # the same shape as the LHS.
                if self.rhs_is_whole_array(node.value, target.id):
                    expanded = self.expand_(target, node.value, None)
                    if expanded:
                        return expanded
        return UNCHANGED

    def refuse_boolean_gather(self, value: ast.expr) -> None:
        """Refuse ``arr[m]`` where ``m`` is a proven boolean array: numpy compacts rather than gathers,
        and indexing through 0/1 truth values silently bins wrong. The scatter side already refuses
        this.
        """
        for sub in walk_nodes(value):
            if not (
                isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and isinstance(sub.slice, ast.Name)
            ):
                continue
            if self.local_dtypes.get(sub.slice.id) in ("bool", "bool_"):
                raise NotImplementedError(
                    f"{ast.unparse(sub)}: {sub.slice.id!r} is a boolean MASK, so this "
                    f"selects a SHORTER array, not one element per index; indexing "
                    f"through its 0/1 values would be a wrong answer"
                )

    def norm_(self, shape: tuple[str, ...]) -> tuple[str, ...]:
        """Shape tokens with scalar-dim locals resolved, then folded -- the comparison form."""
        key = tuple(str(t) for t in shape)
        got = self._norm_memo.get(key)
        if got is None:
            got = normalise_shape(substitute_inlined_scalar_defs(key, self._scalar_defs))
            self._norm_memo[key] = got
        return got

    def rhs_is_whole_array(self, expr: ast.expr, lhs_name: str) -> bool:
        """Every array Name referenced in ``expr`` has a shape equal or broadcastable to the LHS
        (rank <=, axis equal or 1). Names under a Subscript's ``.value`` are skipped.
        """
        target_shape = self.shape_table.get(lhs_name)
        if target_shape is None:
            return False
        target_norm = self.norm_(target_shape)
        # Collect Names that appear as a Subscript value -- those
        # are accessed in lower-rank form via the Subscript, so the
        # bare Name's full-rank shape is not the relevant constraint.
        subscript_targets: set[str] = set()
        for sub in walk_nodes(expr):
            if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                subscript_targets.add(sub.value.id)
        has_array = False
        for sub in walk_nodes(expr):
            if isinstance(sub, ast.Name):
                if sub.id in subscript_targets:
                    continue
                shape = self.shape_table.get(sub.id)
                if shape is None:
                    continue
                shape_norm = self.norm_(shape)
                if shape_norm == target_norm:
                    has_array = True
                    continue
                if self.broadcastable_to(shape_norm, target_norm):
                    has_array = True
                    continue
                return False
        return has_array or self.slices_fill(expr, target_norm)

    def slices_fill(self, expr: ast.expr, target_norm: tuple[str, ...]) -> bool:
        """An expression built ONLY from SLICES (``padded[R-r:R+N-r, ...] + padded[R+r:R+N+r, ...]``)
        leaves no bare array Name to constrain, so the extent is read off the slices themselves:
        True when there is one and every one matches the target."""
        has_array = False
        for sub in walk_nodes(expr):
            if not (isinstance(sub, ast.Subscript) and any(isinstance(e, ast.Slice) for e in slice_axes(sub))):
                continue
            extent = iter_extent_of(sub, self.shape_table)
            if extent is None:
                return False
            extent_norm = self.norm_(tuple(ast.unparse(e) for e in extent))
            if not self.same_extent(extent_norm, target_norm):
                return False
            has_array = True
        return has_array

    def same_extent(self, extent: tuple[str, ...], target: tuple[str, ...]) -> bool:
        """Same extent, allowing two spellings of one bound: ``R + N - r - (R - r)`` and
        ``R + N + r - (R + r)`` are both ``N``, and only the symbolic compare says so."""
        if extent == target:
            return True
        if len(extent) == len(target) and all(
            a == b or shape_exprs_equal(a, b) for a, b in zip(extent, target, strict=False)
        ):
            return True
        return self.broadcastable_to(extent, target)

    @staticmethod
    def broadcastable_to(shape: tuple[str, ...], target_shape: tuple[str, ...]) -> bool:
        """Numpy broadcast rule: align shapes right-to-left; each
        dim must match the target or be 1; missing dims are treated
        as 1."""
        if len(shape) > len(target_shape):
            return False
        # Right-align by padding the shorter (``shape``) with implicit 1s.
        offset = len(target_shape) - len(shape)
        for i, s in enumerate(shape):
            if s == target_shape[offset + i]:
                continue
            if s == "1":
                continue
            return False
        return True

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST | list[ast.stmt]:
        """Lower a whole-array augmented assignment or open-mesh scatter-add into loops."""
        self.generic_visit(node)
        if isinstance(node.target, ast.Name) and node.target.id in self.shape_table:
            expanded = self.expand_(node.target, node.value, node.op)
            if expanded:
                return expanded
        # ``A[grid] += rhs`` open-mesh SCATTER-ADD (grid = np.ix_(a, b, c), or an
        # inline ``A[np.ix_(...)] += rhs``): a nested accumulate loop over the
        # Cartesian product of the (distinct-per-axis) index arrays.
        if isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
            ops = self.resolve_ix_operands(node.target)
            if ops is not None:
                scattered = self.expand_ix_scatter(node.target.value, ops, node.value, node.op)
                if scattered is not None:
                    return scattered
        # Fancy-index scatter ``A[idx, c] += rhs``: lowered to snapshot-gather + store (numpy's
        # BUFFERED fancy ``+=``: old value, last-write-wins on duplicate index, NOT accumulate).
        if isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
            scattered = self.expand_fancy_scatter_store(node.target, node.value, node.op)
            if scattered:
                return scattered
        # Partial-index target (``Sigma[k, E, a] += __mm2`` on rank-5): loop the residual axes
        # so the accumulate lands element-by-element.
        if isinstance(node.target, ast.Subscript):
            expanded = self.expand_partial_subscript(node.target, node.value, node.op)
            if expanded:
                return expanded
        return node

    def expand_partial_subscript(
        self, target: ast.Subscript, value: ast.expr, op: ast.operator | None
    ) -> list[ast.stmt]:
        """Expand ``arr[lead] (op)= rhs`` where ``arr[lead]`` indexes only
        the leading axes of a higher-rank ``arr`` -- the trailing axes form
        a residual slice looped element-by-element. Returns [] when the
        target is not a partial scalar index."""
        if not isinstance(target.value, ast.Name):
            return []
        name = target.value.id
        shape = self.shape_table.get(name)
        if not shape:
            return []
        lead = list(target.slice.elts) if isinstance(target.slice, ast.Tuple) else [target.slice]
        if any(isinstance(e, ast.Slice) for e in lead):
            return []
        if any(isinstance(e, ast.Constant) and e.value is None for e in lead):
            return []
        n_trailing = len(shape) - len(lead)
        if n_trailing <= 0:
            return []  # full index -> scalar; nothing to loop
        iters = [f"__w{i}" for i in range(n_trailing)]
        trailing = shape[-n_trailing:]
        lhs_idx = ast.Tuple(elts=list(lead) + [name_(i) for i in iters], ctx=ast.Load())
        lhs_sub = ast.Subscript(value=name_(name), slice=lhs_idx, ctx=ast.Store())
        rhs = SubscriptifyNames(self.shape_table, iters).visit(copy.deepcopy(value))
        # ``op is None`` -> a plain ``arr[lead] = rhs`` store (stencil_4d's
        # ``out_grid[b] = w_dist[-1] * padded[...]`` slice-expression RHS);
        # otherwise the augmented accumulate (``out_grid[b] += ...``).
        leaf: ast.stmt = (
            ast.Assign(targets=[lhs_sub], value=rhs) if op is None else ast.AugAssign(target=lhs_sub, op=op, value=rhs)
        )
        return wrap_for_loops(iters, trailing, [leaf])


def is_plain_unit_slice(e: ast.Slice) -> bool:
    """A unit-step slice with non-negative literal bounds -- the only kind a fancy-store loop sizes."""
    if slice_step_any(e) not in (None, 1):
        return False
    return not any(isinstance(b, ast.Constant) and isinstance(b.value, int) and b.value < 0 for b in (e.lower, e.upper))


def bare_index_arrays(lead: Sequence[ast.expr], name: str, shape_table: dict[str, tuple[str, ...]]) -> OrderedSet[str]:
    """Every Name referenced in ``lead`` as a bare array (whole position or inside arithmetic) that
    is a known 1-D index array, once each. A Name already a Subscript base is an already-
    scalarised element read and is excluded.
    """
    idx_names: OrderedSet[str] = OrderedSet()

    def collect(node: ast.AST, is_subscript_base: bool) -> None:
        if isinstance(node, ast.Name):
            if not is_subscript_base and node.id != name and len(shape_table.get(node.id, ())) == 1:
                idx_names.add(node.id)
            return
        if isinstance(node, ast.Subscript):
            collect(node.value, True)
            collect(node.slice, False)
            return
        for child in ast.iter_child_nodes(node):
            collect(child, False)

    for e in lead:
        collect(e, False)
    return idx_names


class IndexArraysAtIter(ast.NodeTransformer):
    """Replace every occurrence of an index-array Name with ``name[it]``, wherever it sits -- a whole
    lead position, or buried in arithmetic."""

    __slots__ = ("idx_names", "it")

    def __init__(self, idx_names: OrderedSet, it: str) -> None:
        self.idx_names = idx_names
        self.it = it

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """Index an index-array name at the iterator."""
        if node.id in self.idx_names:
            return ast.Subscript(
                value=name_(node.id),
                slice=name_(self.it),
                ctx=ast.Load(),
            )
        return node


def nest_at_iters(body_stmt: ast.stmt, iters: list[str], bounds: Sequence[ast.expr]) -> ast.stmt:
    """``body_stmt`` in ``for iter in range(bound)`` loops, the first iter outermost."""
    for ivar, bound in zip(reversed(iters), reversed(bounds), strict=False):
        body_stmt = range_for(ivar, [copy.deepcopy(bound)], [body_stmt])
    return body_stmt
