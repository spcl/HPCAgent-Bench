# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``np.<ufunc>.at`` unbuffered scatters lowered to explicit loops."""

import ast
import copy
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import ClassVar

from hpcagent_bench.translators.numpyto_common.ast_build import const_int, name_, range_for, walk_nodes
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import broadcast_extents, iter_extent_of
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import const_or_name
from hpcagent_bench.translators.numpyto_common.lib_nodes.scalarize import scalarize_at_iters
from hpcagent_bench.translators.numpyto_common.subscripts import is_full_slice

__all__ = ["ScatterAtRewriter"]


class ScatterAtRewriter(ast.NodeTransformer):
    """Lower ``np.<op>.at(target, idx, vals)`` (unbuffered scatter) into an explicit indexed
    loop, the only correct sequential form for repeated indices.

    Covers arithmetic ops (add/subtract/multiply/divide -> compound assign) and
    maximum/minimum (``t[i] = max(t[i], v)``). ``idx`` is an index-array Name or an
    array-valued expression whose extent :func:`iter_extent_of` resolves; ``vals`` is an
    array expression, its unary negation, or a scalar constant. Anything unresolvable is
    refused rather than mis-lowered.
    """

    __slots__ = ("_n", "bool_names", "shapes", "wrapper_defs")

    #: arithmetic ufuncs -> the compound-assign operator (``t[i] op= v``).
    AUG: ClassVar[dict[str, type[ast.operator]]] = {
        "add": ast.Add,
        "subtract": ast.Sub,
        "multiply": ast.Mult,
        "divide": ast.Div,
        "true_divide": ast.Div,
    }
    #: max/min ufuncs -> a builtin folded into ``t[i] = fn(t[i], v)``.
    FOLD: ClassVar[dict[str, str]] = {"maximum": "max", "minimum": "min"}

    def __init__(
        self,
        shapes: dict[str, tuple[str, ...]],
        bool_names: set[str] | None = None,
        wrapper_defs: dict[str, ast.expr] | None = None,
    ) -> None:
        self.shapes = shapes
        #: Names proven boolean (:func:`collect_bool_names`). A boolean array as a ``.at`` index
        #: is a MASK, not a gather; empty by default for direct rewriter tests.
        self.bool_names: AbstractSet[str] = bool_names or frozenset()
        #: name -> its ``.reshape(-1)`` / ``np.broadcast_to(...)`` RHS for a once-assigned local
        #: alias read inside ``.at()``; lets :meth:`peel_flatten` reach the wrapped operand.
        self.wrapper_defs = wrapper_defs or {}
        self._n = 0

    @staticmethod
    def is_ufunc_at(func: ast.AST) -> str | None:
        """The ufunc name of ``np.<op>.at``, or None."""
        # Attribute chain ``np.<op>.at`` -> Attribute(Attribute(Name('np'), op), 'at')
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "at"
            and isinstance(func.value, ast.Attribute)
            and is_numpy_module(func.value.value)
        ):
            return func.value.attr
        return None

    @staticmethod
    def unwrap_wrapper_call(expr: ast.expr) -> ast.expr | None:
        """The wrapped base operand of a ``<base>.reshape(-1)`` / ``np.reshape(base, -1)`` /
        ``np.broadcast_to(base, shape)`` call, else ``None`` (used by :func:`lp_scatter_at`).
        """
        if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and not expr.keywords):
            return None
        is_np = is_numpy_module(expr.func.value)
        if expr.func.attr == "reshape":
            if is_np and len(expr.args) == 2:
                base, shape_arg = expr.args
            elif not is_np and len(expr.args) == 1:
                base, shape_arg = expr.func.value, expr.args[0]
            else:
                return None
            elt = (
                shape_arg.elts[0]
                if isinstance(shape_arg, (ast.Tuple, ast.List)) and len(shape_arg.elts) == 1
                else shape_arg
            )
            return base if const_int(elt) == -1 else None
        if expr.func.attr == "broadcast_to" and is_np and len(expr.args) == 2:
            return expr.args[0]
        return None

    def peel_flatten(self, expr: ast.expr) -> ast.expr:
        """Strip a bare ``<base>.reshape(-1)`` flatten or ``np.broadcast_to(<base>, shape)`` wrapper,
        returning ``base`` (looking through one alias indirection via :attr:`wrapper_defs`).

        The scatter loop then iterates the pre-flatten axes structurally (no flat-index
        unravelling needed). ``.at`` accumulate/fold ops are commutative over repeated indices, so
        nested-axis order gives the same result; ``broadcast_to`` carries no information the
        scalarizer's standard broadcast rule does not already use.
        """
        if isinstance(expr, ast.Name) and expr.id in self.wrapper_defs:
            return self.peel_flatten(self.wrapper_defs[expr.id])
        base = self.unwrap_wrapper_call(expr)
        return expr if base is None else base

    def refuse_boolean_index(self, idx: ast.expr, op: str) -> None:
        """Refuse a scatter index that reads a boolean array."""
        for n in walk_nodes(idx):
            if isinstance(n, ast.Name) and n.id in self.bool_names:
                raise NotImplementedError(
                    f"np.{op}.at index {ast.unparse(idx)!r} reads boolean {n.id!r} -- "
                    "a boolean array there is a MASK, not a gather"
                )

    def index_extent(self, idx: ast.expr, op: str) -> tuple[ast.expr, tuple]:
        """The peeled index expression and its per-axis extent (shape tokens)."""
        peeled = self.peel_flatten(idx)
        if isinstance(peeled, ast.Name):
            bound = self.shapes.get(peeled.id)
            if not bound:
                raise NotImplementedError(f"np.{op}.at: unknown extent for index '{peeled.id}'")
            return peeled, tuple(bound)
        ext = iter_extent_of(peeled, self.shapes)
        if ext is None:
            raise NotImplementedError(
                f"np.{op}.at: cannot determine scatter extent for index expression {ast.unparse(idx)!r}"
            )
        return peeled, tuple(ast.unparse(e) for e in ext)

    def val_at(self, vals: ast.expr, iters: Sequence[ast.expr]) -> ast.expr:
        """The value of one scatter iteration: a literal as is, an array read at ``iters``."""
        if isinstance(vals, ast.UnaryOp) and isinstance(vals.op, ast.USub):
            return ast.UnaryOp(op=ast.USub(), operand=self.val_at(vals.operand, iters))
        if isinstance(vals, ast.Constant):
            # A scalar fill: every iteration adds/folds the SAME literal, not a
            # per-element gather (azimint's ``np.add.at(counts, bin_id, 1)``).
            return vals
        peeled = self.peel_flatten(vals)
        if iter_extent_of(peeled, self.shapes) is not None:
            return scalarize_at_iters(peeled, iters, self.shapes)
        if isinstance(peeled, ast.Name):
            # Untracked-shape Name: the original bare-Name contract -- read
            # elementwise at the SAME iters the index uses (edge_laplacian's
            # ``flux``, whose shape this rewriter never needed to know).
            slot = iters[0] if len(iters) == 1 else ast.Tuple(elts=list(iters), ctx=ast.Load())
            return ast.Subscript(value=name_(peeled.id), slice=slot, ctx=ast.Load())
        raise NotImplementedError(
            "np.<op>.at value must be an array name, its negation, a scalar constant, or a resolvable array expression"
        )

    def validate_target(self, target: ast.expr, op: str) -> ast.Name | ast.Subscript:
        """A scatter target is a bare Name or a basic-index slice view of one (``base[:, ii]``) with
        exactly one full-slice axis; anything else is refused.
        """
        if isinstance(target, ast.Name):
            return target
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            lead = list(target.slice.elts) if isinstance(target.slice, ast.Tuple) else [target.slice]
            if sum(1 for e in lead if is_full_slice(e)) == 1 and all(
                is_full_slice(e) or not isinstance(e, ast.Slice) for e in lead
            ):
                return target
        raise NotImplementedError(
            f"np.{op}.at needs a Name target or a slice view of one with exactly one "
            f"full-slice axis, not {ast.unparse(target)!r}"
        )

    def write_through_target(
        self, target: ast.Name | ast.Subscript, idx_expr: ast.expr, ctx: ast.expr_context
    ) -> ast.Subscript:
        """``target``'s element-write Subscript with ``idx_expr`` at its single full-slice axis; other lead components pass through."""
        if isinstance(target, ast.Name):
            return ast.Subscript(value=name_(target.id), slice=copy.deepcopy(idx_expr), ctx=ctx)
        lead = list(target.slice.elts) if isinstance(target.slice, ast.Tuple) else [target.slice]
        new_lead = [copy.deepcopy(idx_expr) if is_full_slice(e) else copy.deepcopy(e) for e in lead]
        slot = new_lead[0] if len(new_lead) == 1 else ast.Tuple(elts=new_lead, ctx=ast.Load())
        return ast.Subscript(value=copy.deepcopy(target.value), slice=slot, ctx=ctx)

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        """Lower an ``np.<op>.at`` statement into an indexed loop."""
        call = node.value
        if not isinstance(call, ast.Call):
            return node
        op = self.is_ufunc_at(call.func)
        if op is None:
            return node
        if (op not in self.AUG and op not in self.FOLD) or len(call.args) != 3:
            raise NotImplementedError(f"unsupported np.{op}.at form")
        target, idx, vals = call.args
        # MULTI-index scatter (``np.add.at(out, (idx2d - 1, jk, blk2d - 1), val[:, jk, :])``):
        # tuple of mixed indirect-array/scalar axes, lowered to a loop nest over the broadcast
        # value plane. Restricted to a Name target (no slice-view target).
        if isinstance(idx, ast.Tuple):
            if not isinstance(target, ast.Name):
                raise NotImplementedError(f"np.{op}.at needs a Name target for a multi-index scatter")
            return self.multi_index_scatter(node, op, target, idx, vals)
        target = self.validate_target(target, op)
        self.refuse_boolean_index(idx, op)
        idx_peeled, bound = self.index_extent(idx, op)
        self._n += 1
        # Iterate EVERY axis of the (peeled) index array (not leading-axis-only, which leaves
        # trailing slices unlowered). ``vals`` uses the same iters. 1-D keeps ``__sat{n}``; multi-D
        # suffixes one iter per axis.
        iters = [f"__sat{self._n}"] if len(bound) == 1 else [f"__sat{self._n}_{d}" for d in range(len(bound))]
        iter_nodes = [name_(i) for i in iters]
        # Block-row scatter: iterate over the index AND the trailing target axes so value and
        # target stay the same rank (index-only iteration leaves the value a bare pointer).
        trail: tuple[str, ...] = ()
        if isinstance(target, ast.Name):
            tshape = tuple(self.shapes.get(target.id) or ())
            val_ext = iter_extent_of(self.peel_flatten(vals), self.shapes)
            if len(tshape) > 1 and val_ext is not None and len(val_ext) == len(bound) + len(tshape) - 1:
                trail = tuple(str(t) for t in tshape[1:])
        trail_iters = [f"__sat{self._n}_t{d}" for d in range(len(trail))]
        trail_nodes = [name_(i) for i in trail_iters]
        idx_k = scalarize_at_iters(idx_peeled, iter_nodes, self.shapes)
        val_k = self.val_at(vals, iter_nodes + trail_nodes)

        def cell(ctx: ast.expr_context) -> ast.Subscript:
            base = self.write_through_target(target, idx_k, ctx)
            if not trail_nodes:
                return base
            lead = list(base.slice.elts) if isinstance(base.slice, ast.Tuple) else [base.slice]
            elts = [copy.deepcopy(e) for e in lead] + [copy.deepcopy(t) for t in trail_nodes]
            return ast.Subscript(value=copy.deepcopy(base.value), slice=ast.Tuple(elts=elts, ctx=ast.Load()), ctx=ctx)

        if op in self.AUG:
            stmt: ast.stmt = ast.AugAssign(target=cell(ast.Store()), op=self.AUG[op](), value=val_k)
        else:  # maximum / minimum -> t[i] = fn(t[i], v)
            stmt = ast.Assign(
                targets=[cell(ast.Store())],
                value=ast.Call(func=name_(self.FOLD[op]), args=[cell(ast.Load()), val_k], keywords=[]),
            )
        body: list[ast.stmt] = [stmt]
        for it, ext in zip(
            reversed(iters + trail_iters), reversed(tuple(bound) + trail), strict=False
        ):  # nest deepest-last
            body = [range_for(it, [const_or_name(ext)], body)]
        return ast.copy_location(body[0], node)

    def multi_index_scatter(
        self, node: ast.Expr, op: str, target: ast.Name, idx_tuple: ast.Tuple, vals: ast.expr
    ) -> ast.stmt:
        """Lower a tuple-index ``np.<op>.at(out, (i0, i1, ...), vals)`` scatter: loop over the plane
        ``vals`` defines, scalarise each index component and value, then accumulate
        ``out[idx0, idx1, ...] op= val`` (sequentially correct for duplicate indices).
        """
        # The iteration plane is the numpy BROADCAST of the value and every array-valued index
        # component; fold ALL resolvable extents (each may carry only part of the plane).
        self.refuse_boolean_index(vals, op)
        for comp in idx_tuple.elts:
            self.refuse_boolean_index(comp, op)
        # Peel a ``.reshape(-1)`` / ``np.broadcast_to`` wrapper (or one alias hop) off every
        # component: ``scalarize_at_iters`` cannot decompose either wrapper call.
        vals_p = self.peel_flatten(vals)
        idx_p = [self.peel_flatten(c) for c in idx_tuple.elts]
        ext = None
        for comp in (vals_p, *idx_p):
            comp_ext = iter_extent_of(comp, self.shapes)
            if comp_ext is None:
                continue
            ext = comp_ext if ext is None else broadcast_extents(ext, comp_ext)
        if ext is None:
            raise NotImplementedError("multi-index np.<op>.at: cannot determine scatter extent")
        self._n += 1
        iters = [f"__sat{self._n}_{d}" for d in range(len(ext))]
        iter_nodes = [name_(i) for i in iters]
        idx_scalars = [scalarize_at_iters(c, iter_nodes, self.shapes) for c in idx_p]
        val_s = scalarize_at_iters(vals_p, iter_nodes, self.shapes)
        slot = ast.Tuple(elts=idx_scalars, ctx=ast.Load())
        lhs = ast.Subscript(value=name_(target.id), slice=slot, ctx=ast.Store())
        if op in self.AUG:
            stmt: ast.stmt = ast.AugAssign(target=lhs, op=self.AUG[op](), value=val_s)
        else:  # maximum / minimum -> t[i] = fn(t[i], v)
            cur = ast.Subscript(
                value=name_(target.id),
                slice=ast.Tuple(elts=list(idx_scalars), ctx=ast.Load()),
                ctx=ast.Load(),
            )
            stmt = ast.Assign(
                targets=[lhs],
                value=ast.Call(func=name_(self.FOLD[op]), args=[cur, val_s], keywords=[]),
            )
        body: list[ast.stmt] = [stmt]
        for d in reversed(range(len(ext))):
            # ``iter_extent_of`` already returns each extent as an AST node
            # (a Name like ``nproma`` or a computed length), so it is the
            # loop's ``range`` bound directly.
            body = [range_for(iters[d], [copy.deepcopy(ext[d])], body)]
        return ast.copy_location(body[0], node)
