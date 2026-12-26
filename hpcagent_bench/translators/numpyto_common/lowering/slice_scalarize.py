# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Slice subscripts rewritten to scalar reads at the fused loop indices."""

import ast
import copy
from collections.abc import Mapping, Sequence
from typing import Any

from hpcagent_bench.translators.numpyto_common.ast_build import name_
from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import extent_is_scalar, iter_extent_of
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import (
    const_,
    const_or_name,
    is_scalar_axis,
    slice_axes,
    slice_step_any,
    step_is_negative,
    step_node,
)
from hpcagent_bench.translators.numpyto_common.lowering.chains import CHAINED_VIEW, counts_from_end
from hpcagent_bench.translators.numpyto_common.lowering.indexing import (
    LOWERED_ELEMENTWISE,
    advanced_runs,
    basic_axis_count,
    binop,
    broadcast_reshape_entries,
    gather_slice_offset,
    name_of_subscript,
    np_func_name,
    shift_index,
    slice_free_gather_layout,
)
from hpcagent_bench.translators.numpyto_common.lowering.mathfuncs import NP_ELEMENTWISE
from hpcagent_bench.translators.numpyto_common.lowering.shape_reads import is_newaxis, negative_literal_offset
from hpcagent_bench.translators.numpyto_common.subscripts import index_slot, is_full_slice

__all__ = ["SliceToScalarRewriter", "fold_offset", "is_unit_extent"]


class SliceToScalarRewriter(ast.NodeTransformer):
    """Replace slice-bearing Subscripts with scalar subscripts at the iteration variables; offset between RHS and LHS slice starts flows through
    (``X[c:d]`` -> ``X[i + (c - lhs_start)]``).
    """

    __slots__ = ("_slice_iter_names", "array_shapes", "iter_vars", "lhs_dims", "lhs_name", "lhs_ranges")

    def __init__(
        self,
        array_shapes: Mapping[str, Sequence[str]],
        iter_vars: Sequence[ast.Name | None],
        lhs_ranges: Sequence[tuple[ast.expr | int, ...]],
        lhs_name: str | None,
        lhs_dims: Sequence[ast.expr],
    ) -> None:
        self.array_shapes: Mapping[Any, Any] = array_shapes
        self.iter_vars: Sequence[Any] = iter_vars
        self.lhs_ranges: Sequence[tuple[Any, ...]] = lhs_ranges
        self.lhs_name = lhs_name
        self.lhs_dims = lhs_dims
        # Iter vars for slice axes only, in order.
        self._slice_iter_names = [
            iv.id for iv, dim in zip(iter_vars, lhs_dims, strict=False) if isinstance(dim, ast.Slice) and iv is not None
        ]

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        """Scalarize the operands of a binary operation."""
        node.left = self.maybe_subscriptify(self.visit(node.left))
        node.right = self.maybe_subscriptify(self.visit(node.right))
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        """Scalarize the operand of a unary operation."""
        # A bare array Name nested in a unary op (``-ft_e``) must be
        # subscriptified too -- otherwise it stays a whole-array operand inside
        # the per-element store (ICON ddt_vn_cor's ``clin * (-ft_e)``).
        node.operand = self.maybe_subscriptify(self.visit(node.operand))
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        """Scalarize the operands of a comparison."""
        # Same rule as BinOp: ``(cj_list == ci_sh)[:, None, None]`` left ``cj_list`` a whole-array
        # operand inside a per-element store, which C++ rejects outright as a pointer/integer
        # comparison and C compiles into a silent pointer compare.
        node.left = self.maybe_subscriptify(self.visit(node.left))
        node.comparators = [self.maybe_subscriptify(self.visit(c)) for c in node.comparators]
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        """Scalarize the operands of a boolean operation."""
        node.values = [self.maybe_subscriptify(self.visit(v)) for v in node.values]
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Scalarize the arguments of an elementwise call."""
        # Scalarise ARGUMENTS of elementwise ufuncs as for BinOp/UnaryOp (a whole-array pointer
        # picks the wrong overload); reductions legitimately take the whole array.
        self.generic_visit(node)
        if np_func_name(node.func) in (NP_ELEMENTWISE | LOWERED_ELEMENTWISE):
            node.args = [self.maybe_subscriptify(a) for a in node.args]
        return node

    def maybe_subscriptify(self, node: ast.expr) -> ast.expr:
        """If ``node`` is a bare Name(arr) whose rank fits the LHS iteration nest, return
        ``arr[iter_vars]``: straight mapping when equal rank, trailing iters (broadcast) when lower.
        Only called from inside ``visit_BinOp``.
        """
        if not isinstance(node, ast.Name):
            return node
        if not isinstance(node.ctx, ast.Load):
            return node
        shape = self.array_shapes.get(node.id)
        if not shape:
            return node
        if len(shape) > len(self._slice_iter_names):
            return node
        # A bare Name here is a 0-based operand (hoisted matmul/dot temp): read it at
        # ``iter - lhs_start`` so a non-zero-start destination pulls element 0 into row ``i``.
        lhs_slice_starts = [
            rng[0]
            for iv, dim, rng in zip(self.iter_vars, self.lhs_dims, self.lhs_ranges, strict=False)
            if isinstance(dim, ast.Slice) and iv is not None
        ]
        iters = self._slice_iter_names[-len(shape) :]
        starts = lhs_slice_starts[-len(shape) :]
        elts: list[ast.expr] = []
        for dim, iv, start in zip(shape, iters, starts, strict=False):
            # A size-1 axis broadcasts: pin it to index 0 rather than consuming the result-axis iter
            # (otherwise the single-row temp is read out of bounds).
            if str(dim).strip() == "1":
                elts.append(const_(0))
                continue
            ivar = name_(iv)
            if isinstance(start, ast.Constant) and start.value == 0:
                elts.append(ivar)
            else:
                # Copy the shared ``start`` node (also the loop-header bound) so the
                # bare-operand offset does not alias it into two tree positions.
                elts.append(binop(ivar, ast.Sub(), copy.deepcopy(start)))
        slot = elts[0] if len(elts) == 1 else ast.Tuple(elts=elts, ctx=ast.Load())
        return ast.Subscript(value=node, slice=slot, ctx=ast.Load())

    def advanced_rank(self, d: ast.expr) -> int:
        """Result-axis count an advanced index dim contributes: an index array's rank, else 0. Recognises
        expressions like ``ib - 1`` as advanced indices, not just bare Names.
        """
        if isinstance(d, ast.Name):
            return len(self.array_shapes.get(d.id) or ())
        if isinstance(d, ast.Slice) or is_newaxis(d):
            return 0
        ext = iter_extent_of(d, self.array_shapes)
        return len(ext) if ext is not None and not extent_is_scalar(ext) else 0

    def advanced_extent(self, d: ast.expr) -> Sequence[str]:
        """Result extent tokens an advanced-index dim contributes (shape tokens, so ``"1"`` comparison
        works for broadcasting).
        """
        if isinstance(d, ast.Name):
            return self.array_shapes.get(d.id) or ()
        ext = iter_extent_of(d, self.array_shapes)
        return tuple(ast.unparse(e) for e in ext) if ext else ()

    def bind_gather_operand(self, d: ast.expr, giters: list[ast.expr]) -> ast.expr:
        """Subscript every index-array Name inside ``d`` at the shared gather iters. A Name already a
        subscript base is skipped unless that subscript carries the gathered axes as bare ``:``.
        """
        shapes = self.array_shapes

        class AtIters(ast.NodeTransformer):
            __slots__ = ()

            def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
                sh = shapes.get(node.value.id) if isinstance(node.value, ast.Name) else None
                elts = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                # A BOUNDED slice axis (minife's ``p[cols[:nnz]]``) carries a gathered result axis
                # exactly as a bare ``:`` does; only its element 0 sits at ``lower`` instead of 0.
                # Binding just the bare ones left the bounded slice for the emitter to reject.
                offs = {k: gather_slice_offset(e) for k, e in enumerate(elts) if isinstance(e, ast.Slice)}
                axes = [k for k, off in offs.items() if off is not None]
                slice_offsets = {k: off for k, off in offs.items() if off is not None}
                # A newaxis carries a result axis but no source axis: it consumes one shared gather iter
                # and emits nothing; the source-axis pointer skips it so axis sizes still match.
                newaxes = [k for k, e in enumerate(elts) if is_newaxis(e)]
                result_axes = sorted(axes + newaxes)
                src_axis_of: dict[int, int] = {}
                src_axis = 0
                for k, e in enumerate(elts):
                    if is_newaxis(e):
                        continue
                    src_axis_of[k] = src_axis
                    src_axis += 1
                if sh and axes and len(axes) == len(offs) and len(result_axes) <= len(giters):
                    own = giters[len(giters) - len(result_axes) :]
                    for g, k in zip(own, result_axes, strict=False):
                        if k in newaxes:
                            continue
                        src = src_axis_of[k]
                        axis_len = sh[src] if src < len(sh) else None
                        if is_full_slice(elts[k]) and str(axis_len).strip() == "1":
                            elts[k] = const_(0)
                        else:
                            elts[k] = shift_index(copy.deepcopy(g), slice_offsets[k])
                    elts = [e for k, e in enumerate(elts) if k not in newaxes]
                    node.slice = elts[0] if len(elts) == 1 else ast.Tuple(elts=elts, ctx=ast.Load())
                    return node
                node.slice = self.visit(node.slice)
                return node

            def visit_Name(self, node: ast.Name) -> ast.AST:
                sh = shapes.get(node.id)
                if not sh or len(sh) > len(giters):
                    return node
                own = giters[len(giters) - len(sh) :]
                elts = [const_(0) if str(x).strip() == "1" else copy.deepcopy(g) for x, g in zip(sh, own, strict=False)]
                slot = elts[0] if len(elts) == 1 else ast.Tuple(elts=elts, ctx=ast.Load())
                return ast.Subscript(value=node, slice=slot, ctx=ast.Load())

        return AtIters().visit(copy.deepcopy(d))

    @staticmethod
    def iter_minus_start(iter_name: ast.Name, start: ast.expr) -> ast.expr:
        """The LOCAL result position ``iter - lhs_start`` (or just ``iter`` when the
        LHS slice starts at 0). A gather-index array / trailing source axis reads at
        its 0-based position within the slice, not the absolute destination index."""
        iv = name_(iter_name.id)
        if isinstance(start, ast.Constant) and start.value == 0:
            return iv
        # Copy ``start``: it is the SAME node object as the loop-header ``range``
        # lower bound, so embedding it directly would alias one mutable subtree into
        # two live tree positions (a later in-place rewrite of one corrupts both).
        return binop(iv, ast.Sub(), copy.deepcopy(start))

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Replace a slice subscript with its scalar subscript at the loop iterators."""
        if not isinstance(node.value, ast.Name):
            reshaped = self.computed_base_reshape(node)
            if reshaped is not None:
                return reshaped
            merged = self.merge_view_gather(node)
            if merged is not None:
                return merged
        # Advanced indices separated by a slice/newaxis are front-placed in numpy, so pre-resolve
        # them BEFORE generic_visit recurses into compound index operands and aligns them trailing.
        front = self.front_placed_gather(node)
        if front is not None:
            node = front
        # An advanced index EXPRESSION must survive generic_visit intact (visit_BinOp would
        # subscript it right-aligned against the whole nest, reading the wrong iter).
        keep = {
            i: copy.deepcopy(d)
            for i, d in enumerate(slice_axes(node))
            if not isinstance(d, ast.Name) and self.advanced_rank(d) >= 1
        }
        self.generic_visit(node)
        if keep:
            restored = slice_axes(node)
            for i, d in keep.items():
                restored[i] = d
            node.slice = restored[0] if len(restored) == 1 else ast.Tuple(elts=restored, ctx=ast.Load())
        dims = slice_axes(node)
        if not any(isinstance(d, ast.Slice) for d in dims):
            return self.slice_free_read(node, dims)
        return self.sliced_read(node, dims)

    def computed_base_reshape(self, node: ast.Subscript) -> ast.expr | None:
        """Pure broadcast-reshape on a non-Name value: slice is only ``:`` and newaxis; scalarise the
        inner expression against the iters mapped to ``:`` axes before generic_visit.
        """
        elts0 = broadcast_reshape_entries(node)
        if elts0 is not None:
            lhs_slice_iters = [
                (iv, rng[0])
                for iv, dim, rng in zip(self.iter_vars, self.lhs_dims, self.lhs_ranges, strict=False)
                if isinstance(dim, ast.Slice) and iv is not None
            ]
            align = max(0, len(lhs_slice_iters) - len(elts0))
            if len(elts0) <= len(lhs_slice_iters):
                sub_iters = [lhs_slice_iters[align + pos] for pos, e in enumerate(elts0) if is_full_slice(e)]
                sub = SliceToScalarRewriter(
                    self.array_shapes,
                    [iv for iv, unused in sub_iters],
                    [(lo, lo) for unused, lo in sub_iters],
                    None,
                    [ast.Slice(lower=None, upper=None, step=None) for unused in sub_iters],
                )
                return sub.visit(copy.deepcopy(node.value))
        return None

    def slice_free_read(self, node: ast.Subscript, dims: list[ast.expr]) -> ast.expr:
        """A subscript with no explicit ``:``: advanced-index gather (:meth:`slice_free_gather`), partial
        scalar index on a higher-rank array (residual axes take trailing LHS iters at local
        position), or fully scalar-indexed element read with negatives resolved.
        """
        # A partial scalar index on a higher-rank array leaves trailing axes implicit
        # (``dH[a, b, j]`` -> ``dH[a, b, j, :, :]``): pad them with the trailing LHS slice iters.
        name = name_of_subscript(node)
        source_shape = self.array_shapes.get(name) if name else None
        # Fancy gather: a dim that is an index-array Name gathers along that source axis
        # (``momentum[nb]`` on (ncells, 3) -> ``momentum[nb[i], j]``). Adjacent index arrays
        # broadcast into ONE shared block of result axes (``A[idx, lev, blk]`` rank 3, not 9);
        # trailing source axes consume the rest. A sliced index array trimmed to the gathered rank
        # is the same advanced index as a bare Name.
        if name is not None and source_shape is not None and any(self.advanced_rank(d) >= 1 for d in dims):
            gathered = self.slice_free_gather(node, dims, name, source_shape)
            if gathered is not None:
                return gathered
        if (
            source_shape is not None
            and len(dims) < len(source_shape)
            and not any(isinstance(d, ast.Constant) and d.value is None for d in dims)
        ):
            lhs_pairs = [
                (iv, rng[0])
                for iv, dim, rng in zip(self.iter_vars, self.lhs_dims, self.lhs_ranges, strict=False)
                if isinstance(dim, ast.Slice) and iv is not None
            ]
            n_trailing = len(source_shape) - len(dims)
            if 0 < n_trailing <= len(lhs_pairs):
                # Implicit trailing source axes read at local slice position ``iter - lhs_start`` so a
                # non-zero-start destination spans the source from 0.
                pad = [self.iter_minus_start(iv, st) for iv, st in lhs_pairs[-n_trailing:]]
                new_slice = ast.Tuple(elts=list(dims) + pad, ctx=ast.Load())
                return ast.Subscript(value=node.value, slice=new_slice, ctx=node.ctx)
        # A fully scalar-indexed read (``w_dist[-1]``) is a scalar element: resolve negative
        # index against the axis length and keep it.
        if source_shape is not None and len(dims) == len(source_shape):
            resolved = [self.resolve_bound(d, name, axis, default=d) for axis, d in enumerate(dims)]
            if any(r is not d for r, d in zip(resolved, dims, strict=False)):
                slot = resolved[0] if len(resolved) == 1 else ast.Tuple(elts=resolved, ctx=ast.Load())
                return ast.Subscript(value=node.value, slice=slot, ctx=node.ctx)
        return node

    def slice_free_gather(
        self, node: ast.Subscript, dims: list[ast.expr], name: str, source_shape: tuple[str, ...]
    ) -> ast.Subscript | None:
        """Fancy gather along source axes with index arrays: adjacent index arrays broadcast into one
        shared block of result axes, each right-aligned with size-1 axes pinned to 0; the gather
        index reads local result position ``iter - lhs_start``. ``None`` when it does not fit the LHS
        slice iters.
        """
        lhs_pairs = [
            (iv, rng[0])
            for iv, dim, rng in zip(self.iter_vars, self.lhs_dims, self.lhs_ranges, strict=False)
            if isinstance(dim, ast.Slice) and iv is not None
        ]
        lhs_iters = [iv for iv, unused in lhs_pairs]
        lhs_starts = [st for unused, st in lhs_pairs]
        run_rank = max((self.advanced_rank(d) for d in dims), default=0)
        kept, group_pos, result_rank, n_trailing = slice_free_gather_layout(dims, run_rank, len(source_shape))
        if result_rank <= len(lhs_iters):
            group_pos += len(lhs_iters) - result_rank
            pos = len(lhs_iters) - n_trailing
            new_elts: list[ast.expr] = []
            for axis, d in enumerate(kept):
                r = self.advanced_rank(d)
                if r >= 1:
                    own_shape = self.advanced_extent(d)
                    # Right-align this operand's own rank within the shared broadcast block; pin size-1 own
                    # axes to 0.
                    base = group_pos + (run_rank - r)
                    # The gather index is the LOCAL result position: read at ``iter - lhs_start`` so a
                    # non-zero-start destination does not run off the index array.
                    giters = [
                        const_(0)
                        if str(own_shape[k]).strip() == "1"
                        else self.iter_minus_start(lhs_iters[base + k], lhs_starts[base + k])
                        for k in range(r)
                    ]
                    new_elts.append(self.bind_gather_operand(d, giters))
                else:
                    new_elts.append(self.resolve_bound(d, name, axis, default=d))
            for unused in range(max(0, n_trailing)):
                new_elts.append(self.iter_minus_start(lhs_iters[pos], lhs_starts[pos]))
                pos += 1
            slot = new_elts[0] if len(new_elts) == 1 else ast.Tuple(elts=new_elts, ctx=ast.Load())
            return ast.Subscript(value=node.value, slice=slot, ctx=node.ctx)
        return None

    def sliced_read(self, node: ast.Subscript, dims: list[ast.expr]) -> ast.Subscript:
        """A subscript with explicit ``:`` axes, each mapped onto the LHS slice iters."""
        rhs_name = name_of_subscript(node)
        # The LHS has N slice axes: collect iter vars + LHS lo in order; RHS slice axes consume
        # that sequence in order.
        lhs_slice_iters = [
            (iv, rng[0])
            for iv, dim, rng in zip(self.iter_vars, self.lhs_dims, self.lhs_ranges, strict=False)
            if isinstance(dim, ast.Slice) and iv is not None
        ]
        # numpy broadcasting aligns operand axes from the RIGHT: Slice/newaxis contributes one
        # result axis, an advanced index contributes its rank, a scalar index none. Result axes map
        # onto LHS slice iters right-aligned (``align`` = rank difference). Adjacent index arrays
        # broadcast into one block of result axes.
        run_rank = max((self.advanced_rank(d) for d in dims), default=0)
        block: list[tuple[ast.Name, ast.expr]] | None = None
        # Source axes past the last index are implicit full slices, result axes like any other:
        # ``t[:, -1]`` on a 5-D temp has four, and leaving the three trailing ones out of the
        # alignment bound its ``:`` to the innermost iter.
        source_axes_consumed = sum(1 for d in dims if not (isinstance(d, ast.Constant) and d.value is None))
        source_shape = self.array_shapes.get(rhs_name)
        implicit = max(0, len(source_shape) - source_axes_consumed) if source_shape is not None else 0
        align = max(0, len(lhs_slice_iters) - run_rank - basic_axis_count(dims) - implicit)
        idx_nodes: list[ast.expr] = []
        rhs_slice_idx = 0
        # ``axis`` is the SOURCE axis a dim reads, not its position in ``dims``: a newaxis consumes
        # no source axis, so broadcast pinning checks the right axis.
        source_axes = []
        consumed = 0
        for d in dims:
            source_axes.append(consumed)
            if not (isinstance(d, ast.Constant) and d.value is None):
                consumed += 1
        for axis, d in zip(source_axes, dims, strict=False):
            if isinstance(d, ast.Constant) and d.value is None:
                # numpy newaxis -- result-axis inserter; consume one
                # LHS slice iter but emit no source-axis index. The
                # broadcast pulls the source through the size-1 axis.
                rhs_slice_idx += 1
                continue
            # Advanced index mixed with slices: a rank-r index array consumes r
            # result axes and reads ``IDX[(those iters)]`` along this source axis
            # (``x1[:, _VOLU_PERM]`` -> ``x1[w0, _VOLU_PERM[w1, w2]]``).
            r = self.advanced_rank(d)
            if r >= 1:
                if block is None and align + rhs_slice_idx + run_rank <= len(lhs_slice_iters):
                    block = lhs_slice_iters[align + rhs_slice_idx : align + rhs_slice_idx + run_rank]
                    rhs_slice_idx += run_rank
                if block is not None:
                    # Gather index reads at the LOCAL result position (iter - start),
                    # so a non-zero-start LHS slice indexes the length-matched index
                    # array within bounds. Each array right-aligns its own rank in the block.
                    giters = [self.iter_minus_start(iv, start) for iv, start in block[run_rank - r :]]
                    idx_nodes.append(self.bind_gather_operand(d, giters))
                    continue
            if not isinstance(d, ast.Slice):
                idx_nodes.append(self.resolve_bound(d, rhs_name, axis, default=d))
                continue
            if align + rhs_slice_idx >= len(lhs_slice_iters):
                # More RHS slices than LHS slice axes -- keep the slice
                # for downstream emission to flag.
                idx_nodes.append(d)
                continue
            ivar_node, lhs_start = lhs_slice_iters[align + rhs_slice_idx]
            rhs_slice_idx += 1
            idx_nodes.append(self.slice_axis_index(d, axis, rhs_name, ivar_node, lhs_start))
        # Implicit trailing axes: pad ``idx_nodes`` with remaining LHS iters so the emitted
        # Subscript covers every source axis (newaxis consumes no source axis).
        if source_shape is not None:
            while source_axes_consumed < len(source_shape) and align + rhs_slice_idx < len(lhs_slice_iters):
                ivar_node, lhs_start = lhs_slice_iters[align + rhs_slice_idx]
                rhs_slice_idx += 1
                source_axes_consumed += 1
                idx_nodes.append(self.iter_minus_start(ivar_node, lhs_start))
        new_slice = idx_nodes[0] if len(idx_nodes) == 1 else ast.Tuple(elts=idx_nodes, ctx=ast.Load())
        return ast.Subscript(value=node.value, slice=new_slice, ctx=node.ctx)

    def slice_axis_index(
        self, d: ast.Slice, axis: int, rhs_name: str | None, ivar_node: ast.Name, lhs_start: ast.expr
    ) -> ast.expr:
        """Source index an RHS slice axis reads at LHS iter ``ivar_node``: slice start for length-1
        (broadcast), ``lo + (ivar - lhs_start) * k`` for stride k (reverse without start begins at
        ``axis_len - 1``), else iter shifted by ``rhs_start - lhs_start``.
        """
        step = slice_step_any(d)
        rhs_start = self.resolve_bound(d.lower, rhs_name, axis, default=const_(0))
        ivar = name_(ivar_node.id)
        # numpy KEEPS an axis a slice produced even at length 1 and broadcasts it: advance with
        # the iter var only when the length is > 1; otherwise emit the start (an integer index is
        # the separate rule that drops the axis).
        rhs_stop = self.resolve_bound(d.upper, rhs_name, axis, default=const_(0)) if d.upper is not None else None
        src_shape = self.array_shapes.get(rhs_name)
        axis_len = src_shape[axis] if src_shape and axis < len(src_shape) else None
        if is_unit_extent(rhs_start, rhs_stop, axis_len):
            return rhs_start
        if step is not None and step != 1:
            # Strided RHS slice ``a[lo:hi:k]``: source index for position ``pos = ivar - lhs_start``
            # is ``lo + pos*k`` (``k`` may be a symbolic ABI stride). A negative step with omitted
            # start begins at ``axis_len - 1``, not 0.
            if step_is_negative(step) and d.lower is None:
                ss = self.array_shapes.get(rhs_name)
                if ss and axis < len(ss):
                    al_ = const_or_name(str(ss[axis]))
                    rhs_start = binop(al_, ast.Sub(), const_(1))
                else:
                    # Without the axis length a reverse slice cannot be seeded at ``axis_len - 1``; refuse
                    # rather than emit a negative out-of-bounds read.
                    raise NotImplementedError(f"reverse slice of {rhs_name!r} needs a known axis length")
            pos: ast.expr = ivar
            if not (isinstance(lhs_start, ast.Constant) and lhs_start.value == 0):
                pos = binop(ivar, ast.Sub(), lhs_start)
            scaled = binop(pos, ast.Mult(), step_node(step))
            if isinstance(rhs_start, ast.Constant) and rhs_start.value == 0:
                return scaled
            return binop(scaled, ast.Add(), rhs_start)
        offset = fold_offset(rhs_start, lhs_start)
        if offset is None:
            return binop(ivar, ast.Add(), binop(rhs_start, ast.Sub(), lhs_start))
        if offset == 0:
            return ivar
        if offset > 0:
            return binop(ivar, ast.Add(), const_(offset))
        return binop(ivar, ast.Sub(), const_(-offset))

    def merge_view_gather(self, node: ast.Subscript) -> ast.Subscript | None:
        """``A[2, :3][:, idx]`` read as one element of ``A``, or ``None`` if not a gather on a basic view
        of a sized array. Outer entries scalarize against view axes first to settle numpy placement.
        """
        base = self.view_base(node)
        inner = node.value
        if base is None or not isinstance(inner, ast.Subscript):
            return None
        view_index = self.view_index(node)
        if view_index is None:
            return None
        entries: list[ast.expr] = []
        view_axes = iter(view_index)
        for axis, d in enumerate(slice_axes(inner)):
            if isinstance(d, ast.Slice):
                start = self.resolve_bound(d.lower, base.id, axis, default=const_(0))
                entries.append(shift_index(next(view_axes), start))
            else:
                entries.append(self.resolve_bound(d, base.id, axis, default=d))
        entries.extend(view_axes)
        return ast.Subscript(value=base, slice=index_slot(entries), ctx=node.ctx)

    def view_base(self, node: ast.Subscript) -> ast.Name | None:
        """The sized base of the basic-indexed view ``node`` gathers from, or ``None``."""
        inner = node.value
        if not (isinstance(inner, ast.Subscript) and isinstance(inner.value, ast.Name)):
            return None
        inner_dims = slice_axes(inner)
        if len(inner_dims) > len(self.array_shapes.get(inner.value.id) or ()):
            return None
        basic = all(self.is_basic_view_entry(d) for d in inner_dims)
        return inner.value if basic and any(self.advanced_rank(d) >= 1 for d in slice_axes(node)) else None

    def is_basic_view_entry(self, d: ast.expr) -> bool:
        """An inner entry a scalar index composes onto: a forward, unstrided slice, or one position."""
        if isinstance(d, ast.Slice):
            return d.step is None and not counts_from_end(d.lower)
        return is_scalar_axis(d) and not counts_from_end(d) and self.advanced_rank(d) == 0

    def view_index(self, node: ast.Subscript) -> list[ast.expr] | None:
        """One scalar index per result axis of the view under ``node`` for its outer entries, read at this
        statement's iterators, or ``None`` when they do not scalarize fully."""
        extent = iter_extent_of(node.value, self.array_shapes)
        if not extent:
            return None
        shapes = {**self.array_shapes, CHAINED_VIEW: tuple(ast.unparse(axis) for axis in extent)}
        rewriter = SliceToScalarRewriter(shapes, self.iter_vars, self.lhs_ranges, self.lhs_name, self.lhs_dims)
        view_name = name_(CHAINED_VIEW)
        read = rewriter.visit(ast.Subscript(value=view_name, slice=copy.deepcopy(node.slice), ctx=ast.Load()))
        return self.scalar_view_read(read, len(extent))

    def scalar_view_read(self, read: ast.expr, rank: int) -> list[ast.expr] | None:
        """The ``rank`` indices of ``read`` when it reads the chained view at one element; a slice, newaxis or
        index array left over means the outer entries did not fully scalarize."""
        if not (isinstance(read, ast.Subscript) and isinstance(read.value, ast.Name) and read.value.id == CHAINED_VIEW):
            return None
        index = slice_axes(read)
        unbound = any(isinstance(e, ast.Slice) or is_newaxis(e) or self.advanced_rank(e) >= 1 for e in index)
        return None if unbound or len(index) != rank else index

    def front_placed_gather(self, node: ast.Subscript) -> ast.Subscript | None:
        """Pre-resolve a subscript whose advanced indices are separated by a real slice: the advanced
        operands consume the leading iters as one shared block, then slices/newaxes consume the rest.
        ``None`` otherwise.
        """
        if not (isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Tuple)):
            return None
        name = node.value.id
        source_shape = self.array_shapes.get(name)
        dims = list(node.slice.elts)
        if source_shape is None or not any(isinstance(d, ast.Slice) for d in dims):
            return None

        def own_rank(e: ast.expr) -> int | None:
            if isinstance(e, ast.Slice) or is_newaxis(e):
                return None
            if isinstance(e, ast.Name) and self.array_shapes.get(e.id):
                return len(self.array_shapes[e.id])
            ext = iter_extent_of(e, self.array_shapes)
            return len(ext) if ext is not None and not extent_is_scalar(ext) else 0

        ranks = [own_rank(d) for d in dims]
        if not any(r is not None and r >= 1 for r in ranks):
            return None
        if len(advanced_runs(dims)) <= 1:
            return None  # adjacent -- owned by the existing in-place handling
        lhs_pairs = [
            (iv, rng[0])
            for iv, dim, rng in zip(self.iter_vars, self.lhs_dims, self.lhs_ranges, strict=False)
            if isinstance(dim, ast.Slice) and iv is not None
        ]
        lhs_iters = [iv for iv, unused in lhs_pairs]
        lhs_starts = [st for unused, st in lhs_pairs]
        run_rank = max((r for r in ranks if r is not None and r >= 1), default=0)
        n_other = basic_axis_count(dims)
        if run_rank + n_other > len(lhs_iters):
            return None
        front_iters = lhs_iters[:run_rank]
        front_starts = lhs_starts[:run_rank]
        new_dims: list[ast.expr] = []
        for d, r in zip(dims, ranks, strict=False):
            if r is None or r == 0:
                # A Slice/newaxis, or a plain scalar sitting in the advanced group
                # (numpy counts it "advanced" for adjacency, but it is not a
                # gather operand) -- leave it for the ordinary walk below.
                new_dims.append(d)
                continue
            if isinstance(d, ast.Name):
                giters = [
                    const_(0)
                    if str(self.array_shapes[d.id][k]).strip() == "1"
                    else self.iter_minus_start(front_iters[k], front_starts[k])
                    for k in range(r)
                ]
                gslot = giters[0] if r == 1 else ast.Tuple(elts=giters, ctx=ast.Load())
                new_dims.append(ast.Subscript(value=d, slice=gslot, ctx=ast.Load()))
            else:
                # Scalarise a compound array-valued index expression with a fresh sub-rewriter scoped to
                # the FRONT iters so it does not align against trailing iters.
                sub = SliceToScalarRewriter(
                    self.array_shapes,
                    list(front_iters),
                    [(st, st) for st in front_starts],
                    None,
                    [ast.Slice(lower=None, upper=None, step=None) for unused in front_iters],
                )
                new_dims.append(sub.visit(copy.deepcopy(d)))
        node.slice = ast.Tuple(elts=new_dims, ctx=ast.Load())
        return node

    def resolve_bound(self, bound: ast.expr | None, array_name: str | None, axis: int, default: ast.expr) -> ast.expr:
        """Mirror of :meth:`SliceFusion.resolve_bound` for the RHS scalarizer: resolve negative bounds
        against the operand's shape (not LHS) so ``A[1:-1, ...]`` gets proper loop bounds.
        """
        if bound is None:
            return default
        shape = self.array_shapes.get(array_name) if array_name else None
        k = negative_literal_offset(bound)
        if k is not None and shape and axis < len(shape):
            axis_len = const_or_name(str(shape[axis]))
            return binop(axis_len, ast.Sub(), const_(k))
        return bound


def is_unit_extent(start: ast.expr, stop: ast.expr | None, axis_len: object = None) -> bool:
    """Whether a slice is exactly one element long (``[0:1]``, ``[k:k+1]``, or a full slice over an
    axis whose ``axis_len`` is 1). A length-1 slice keeps its axis and broadcasts, unlike an
    integer index.
    """
    if stop is None:
        return str(axis_len).strip() == "1"
    if fold_offset(stop, start) == 1:
        return True
    return (
        isinstance(stop, ast.BinOp)
        and isinstance(stop.op, ast.Add)
        and isinstance(stop.right, ast.Constant)
        and stop.right.value == 1
        and ast.dump(stop.left) == ast.dump(start)
    )


def fold_offset(rhs_start: ast.expr, lhs_start: ast.expr) -> int | None:
    """Integer offset ``rhs_start - lhs_start`` when both are int constants, else ``None`` (keeps
    emitted offsets readable, e.g. ``A[i-1]``).
    """
    if (
        isinstance(rhs_start, ast.Constant)
        and isinstance(lhs_start, ast.Constant)
        and isinstance(rhs_start.value, int)
        and isinstance(lhs_start.value, int)
    ):
        return rhs_start.value - lhs_start.value
    return None
