# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tuple-returning helpers folded into templated expressions spliced at each call."""

import ast
import copy
from collections.abc import Sequence

from hpcagent_bench.translators.numpyto_common import dtypes
from hpcagent_bench.translators.numpyto_common.ast_build import walk_nodes
from hpcagent_bench.translators.numpyto_common.frontend.axes import AxisReshapeToIndexing
from hpcagent_bench.translators.numpyto_common.frontend.body_rewrites import native_desugar
from hpcagent_bench.translators.numpyto_common.frontend.helper_params import infer_helper_params
from hpcagent_bench.translators.numpyto_common.frontend.helper_specialize import bind_call_constants, substitute_names
from hpcagent_bench.translators.numpyto_common.frontend.inlining import strip_docstrings_
from hpcagent_bench.translators.numpyto_common.frontend.module_constants import inline_module_constants
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc, KernelIR, ScalarDesc, SymbolDesc
from hpcagent_bench.translators.numpyto_common.numpy_desugar import rank_table
from hpcagent_bench.translators.numpyto_common.tuple_desugar import desugar_tuples

__all__ = [
    "InlineTupleHelperCalls",
    "desugar_helper_tuples",
    "fold_call_arg_constant",
    "folded_straight_line",
    "return_expression",
    "rewrite_helper_axes",
    "tuple_leaves",
    "tuple_template_for_call",
]


def desugar_helper_tuples(
    hfn: ast.FunctionDef, arrays: list[ArrayDesc], scalars: list[ScalarDesc], symbols: Sequence[SymbolDesc] = ()
) -> None:
    """Run :func:`desugar_tuples` on a helper that survived inlining, against its own param ranks.

    A helper is a separate :class:`KernelIR` that must fold its own ``x.ndim`` idioms.
    ``symbols`` count as int scalars too so ``isinstance(value, tuple)`` can decide.
    """
    ranks = rank_table(hfn, {a.name: len(a.shape) for a in arrays})
    # ScalarDesc.dtype is already canonicalized (see ScalarDesc.__post_init__), so a plain name-shape
    # check is exact here -- same split the emitters use, not a guess.
    int_scalars = frozenset(s.name for s in scalars if dtypes.is_integer(s.dtype)) | frozenset(s.name for s in symbols)
    float_scalars = frozenset(s.name for s in scalars if s.dtype.startswith("float"))
    desugar_tuples(hfn, int_scalars=int_scalars, float_scalars=float_scalars, arrays=frozenset(ranks), ranks=ranks)


def fold_call_arg_constant(
    arg: ast.expr, arrays: list[ArrayDesc], scalars: list[ScalarDesc], symbols: Sequence[SymbolDesc] = ()
) -> ast.Constant | None:
    """``arg`` reduced to a literal against the kernel's rank/scalar tables, or ``None``.
    Reuses :func:`desugar_helper_tuples` on a one-line probe.
    """
    probe = ast.parse("def __probe():\n return __ARG__\n").body[0]
    if not (isinstance(probe, ast.FunctionDef) and isinstance(probe.body[0], ast.Return)):
        raise TypeError("the probe source is a one-line function returning a value")
    probe.body[0].value = copy.deepcopy(arg)
    ast.fix_missing_locations(probe)
    desugar_helper_tuples(probe, arrays, scalars, symbols)
    returned = probe.body[0]
    folded = returned.value if isinstance(returned, ast.Return) else None
    return folded if isinstance(folded, ast.Constant) else None


def rewrite_helper_axes(hfn: ast.FunctionDef, arrays: list[ArrayDesc], scalars: list[ScalarDesc]) -> None:
    """The axis-to-indexing rewrite the kernel body gets (expand_dims/squeeze/swapaxes/moveaxis),
    run against the helper's own param ranks for helpers that survive inlining.
    """
    ranks = {a.name: len(a.shape) for a in arrays}
    AxisReshapeToIndexing(rank_table(hfn, ranks), frozenset(s.name for s in scalars)).visit(hfn)
    ast.fix_missing_locations(hfn)


def folded_straight_line(body: Sequence[ast.stmt]) -> list[ast.stmt] | None:
    """``body`` with its leading single-assignment locals folded into the statements that read them,
    so a tuple-returning helper can be spliced as one expression. Only across a run of assignments
    bound once; a rebinding declines.
    """
    folded: dict[str, ast.expr] = {}
    out: list[ast.stmt] = []
    for stmt in strip_docstrings_(body):  # a helper's docstring is an Expr, and it is the FIRST statement
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in folded:
                return None
            value = substitute_names(copy.deepcopy(stmt.value), folded)  # a later local may read an earlier one
            folded[name] = value
            continue
        if not isinstance(stmt, (ast.If, ast.Return)):
            return None
        # The locals are interleaved WITH the guards, not merely ahead of them: ``_tap_span``
        # bails, computes ``iz_hi``, bails again, then computes the bounds it returns. A guard that
        # rebound a folded name would make one substitution stand for two values, so decline.
        if any(
            isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store) and sub.id in folded
            for sub in walk_nodes(stmt)
        ):
            return None
        kept = copy.deepcopy(stmt)
        substitute_names(kept, folded)
        out.append(kept)
    return out


def return_expression(body: Sequence[ast.stmt]) -> ast.expr | None:
    """A body that only ever returns, collapsed into one expression (undecided guards stay as
    ``IfExp`` for the splice site), or ``None``.
    """
    if not body:
        return None
    head = body[0]
    if isinstance(head, ast.Return):
        return head.value
    if not isinstance(head, ast.If):
        return None
    taken = return_expression(head.body)
    other = return_expression(head.orelse or body[1:])
    if taken is None or other is None:
        return None
    return ast.IfExp(test=head.test, body=taken, orelse=other)


def tuple_leaves(expr: ast.expr) -> list[ast.expr]:
    """The values an ``IfExp`` chain can evaluate to, in branch order."""
    if isinstance(expr, ast.IfExp):
        return tuple_leaves(expr.body) + tuple_leaves(expr.orelse)
    return [expr]


def tuple_template_for_call(
    hdef: ast.FunctionDef,
    call: ast.Call,
    tree: ast.Module,
    parent: KernelIR,
    arr_by: dict[str, ArrayDesc],
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    kernel_fn: ast.FunctionDef,
) -> ast.expr | None:
    """``hdef`` folded against this call's arguments as one spliceable expression, or ``None``.

    Only ARRAY parameters carry a descriptor into the fold; a scalar parameter's kind comes from
    the splice-site argument, which this helper's tables cannot see.
    """
    hfn = copy.deepcopy(hdef)
    pnames = [a.arg for a in hfn.args.args]
    inline_module_constants(tree, hfn, pnames)
    native_desugar(hfn)
    consts: dict[str, ast.expr] = {}
    for pname, arg in zip(pnames, call.args, strict=False):
        folded = (
            arg
            if isinstance(arg, ast.Constant)
            else fold_call_arg_constant(arg, parent.arrays, parent.scalars, parent.symbols)
        )
        if folded is not None:
            consts[pname] = folded
    bind_call_constants(hfn, consts)
    arrays, unused_scalars, unused_symbols = infer_helper_params(pnames, call.args, arr_by, sca_by, sym_by, kernel_fn)
    desugar_helper_tuples(hfn, arrays, [], [])
    straight = folded_straight_line(hfn.body)
    expr = return_expression(straight) if straight is not None else None
    if expr is None:
        return None
    leaves = tuple_leaves(expr)
    if not any(isinstance(leaf, ast.Tuple) for leaf in leaves):
        return None
    if not all(isinstance(leaf, ast.Tuple) or (isinstance(leaf, ast.Name) and leaf.id in pnames) for leaf in leaves):
        return None
    return expr


class InlineTupleHelperCalls(ast.NodeTransformer):
    """Replace each call to a tuple-returning helper with that call's own templated result.
    One template per call site, since ``_as_tuple`` depends on its argument's kind.
    """

    __slots__ = ("pnames", "templates")

    def __init__(self, pnames: list[str], templates: dict[int, ast.expr]) -> None:
        self.pnames = pnames
        self.templates = templates

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Replace a tuple helper call with its result template, the arguments substituted."""
        self.generic_visit(node)
        template = self.templates.get(id(node))
        if template is None:
            return node
        substituted = substitute_names(copy.deepcopy(template), dict(zip(self.pnames, node.args, strict=False)))
        return ast.copy_location(substituted, node)
