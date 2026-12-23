# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Axis handling: axis-reshaping calls to indexing, structural constants, runtime-axis dispatch."""

import ast
import copy
from collections.abc import Callable, Mapping, Sequence

from hpcagent_bench.fuzz import ParameterTable
from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_common.ast_build import RenameNames, const_int, literal_loads, name_, walk_nodes
from hpcagent_bench.translators.numpyto_common.frontend.manifest import preset_constant_symbols
from hpcagent_bench.translators.numpyto_common.lib_nodes import slice_axes
from hpcagent_bench.translators.numpyto_common.numpy_desugar import REDUCE_FNS, expr_rank, rank_table
from hpcagent_bench.translators.numpyto_common.subscripts import index_slot, is_full_slice, is_newaxis

__all__ = [
    "AXIS_INSERTS",
    "AXIS_POSITION",
    "AXIS_STRUCTURAL_FNS",
    "MAX_DISPATCH_RANK",
    "AxisChoice",
    "AxisReshapeToIndexing",
    "FoldConstantSymbols",
    "axis_argument",
    "axis_index_spaces",
    "binding_target_leaf_names",
    "is_literal_axis",
    "np_attr_name",
    "reject_symbolic_axis",
    "reject_unsupported_slices",
    "runtime_axis_dispatch",
    "sequence_length",
    "specialize_runtime_axis",
    "structural_constants",
]


class AxisReshapeToIndexing(ast.NodeTransformer):
    """``np.expand_dims``/``np.swapaxes`` -> indexing forms; both need operand rank (negative axis
    counts from result rank), unknown rank leaves the call.
    """

    __slots__ = ("ranks", "scalars")

    def __init__(self, ranks: dict[str, int], scalars: frozenset[str] = frozenset()) -> None:
        self.ranks = ranks
        #: Declared scalar parameters. ``expr_rank`` only tracks arrays, so without these a
        #: ``np.array(constant_value)`` on a scalar knob reads as "rank unknown".
        self.scalars = scalars

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Rewrite an axis-structural NumPy call into the indexing form it equals."""
        self.generic_visit(node)
        name = np_attr_name(node) if isinstance(node.func, ast.Attribute) else None
        if name in AXIS_STRUCTURAL_FNS or name == "norm":
            self.drop_noop_keepdims(node)
        if name == "array" and len(node.args) == 1 and not isinstance(node.args[0], (ast.List, ast.Tuple)):
            # ``np.array(0.0)`` is a 0-d array: the scalar itself. Only when the operand is already
            # a scalar -- ``np.array(some_array)`` is a COPY, and dropping it would alias.
            return node.args[0] if self.is_scalar(node.args[0]) else node
        if name == "norm" and self.is_linalg(node.func) and node.args:
            return self.axis_norm(node)
        if name not in ("expand_dims", "swapaxes", "squeeze", "moveaxis") or not node.args:
            return node
        rank = expr_rank(node.args[0], self.ranks)
        axes = self.literal_axes(node)
        if rank is None or axes is None:
            return node
        if name in ("moveaxis", "swapaxes") and isinstance(node.args[0], ast.Call):
            # These build a PERMUTATION from the rank alone, and a rank read off a nested call is a
            # guess (a wrong perm length is refused and swallowed). Lowering knows the real shape
            # (the call hoister spills to a sized temp), so leave nested-call operands for it.
            return node
        if rank == 0 and name != "expand_dims":
            # Normalise axes with ``% rank``; rank 0 means unresolvable (not None), so decline rather
            # than divide by zero or invent a permutation. ``expand_dims`` is exempt (rank + 1).
            return node
        if name == "expand_dims":
            axis = axes[0] % (rank + 1)
            return self.index_(
                node.args[0], [ast.Constant(value=None) if d == axis else ast.Slice() for d in range(rank + 1)], node
            )
        if name == "squeeze":
            if not isinstance(node.args[0], (ast.Name, ast.Subscript)):
                # An expression operand keeps the call, which the hoister spills to a sized temp: no lowering
                # indexes ``(a + m)[:, 0]``, and the emitter spelled it as pointer arithmetic (dist_mlp_tp).
                return node
            axis = axes[0] % rank
            return self.index_(
                node.args[0], [ast.Constant(value=0) if d == axis else ast.Slice() for d in range(rank)], node
            )
        if name == "moveaxis":
            # A pure index rewrite like swapaxes, but the axis MOVES rather than trades places:
            # pull it out of the identity order and re-insert it at the destination.
            source, destination = (a % rank for a in axes[:2])
            perm = [d for d in range(rank) if d != source]
            perm.insert(destination, source)
            return self.rewrite_(f"np.transpose({ast.unparse(node.args[0])}, ({', '.join(map(str, perm))},))", node)
        i, j = (a % rank for a in axes[:2])
        perm = list(range(rank))
        perm[i], perm[j] = perm[j], perm[i]
        # Never drop an identity perm: it comes from the rank alone and could mean a misread rank
        # (conv_transpose3d's rank-5 moveaxis became an identity copy with a permuted consumer).
        return self.rewrite_(f"np.transpose({ast.unparse(node.args[0])}, ({', '.join(map(str, perm))},))", node)

    @staticmethod
    def drop_noop_keepdims(node: ast.Call) -> None:
        """Delete a literal ``keepdims=False`` from a reduction call (numpy's default; dace reductions
        accept no ``keepdims`` kwarg). A literal ``True`` is left in place: it sets the result rank,
        which this pass cannot restore without shape tokens.
        """
        node.keywords = [
            k
            for k in node.keywords
            if not (
                k.arg == "keepdims"
                and isinstance(k.value, ast.Constant)
                and isinstance(k.value.value, (bool, int))
                and not k.value.value
            )
        ]

    def is_scalar(self, node: ast.expr) -> bool:
        """Rank 0 for certain: a numeric literal or a declared scalar parameter."""
        if isinstance(node, ast.Name):
            return node.id in self.scalars
        return expr_rank(node, self.ranks) == 0

    def is_linalg(self, func: ast.AST) -> bool:
        """``np.linalg.norm``'s callee shape, so a user helper called ``norm`` is not caught."""
        return isinstance(func, ast.Attribute) and isinstance(func.value, ast.Attribute) and func.value.attr == "linalg"

    def axis_norm(self, node: ast.Call) -> ast.expr:
        """``np.linalg.norm(v, axis=k)`` -> ``np.sqrt(np.sum(abs(v) ** 2, axis=k))`` (default 2-norm
        only; ``abs(v)**2`` for complex operands).
        """
        kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
        if "ord" in kw or len(node.args) > 1 or "axis" not in kw:
            return node
        operand = ast.unparse(node.args[0])
        # A TRUE keepdims rides along: dropping it silently changed the result RANK, and l2_norm's
        # ``x / np.linalg.norm(x, axis=1, keepdims=True)`` then broadcast against the wrong axis.
        # A false one is already gone -- :meth:`drop_noop_keepdims` takes it before this runs.
        keep = f", keepdims={ast.unparse(kw['keepdims'])}" if "keepdims" in kw else ""
        return self.rewrite_(f"np.sqrt(np.sum(np.abs({operand}) ** 2, axis={ast.unparse(kw['axis'])}{keep}))", node)

    def literal_axes(self, node: ast.Call) -> list[int] | None:
        """The call's literal axis arguments, or None if one is not literal."""
        kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
        given = list(node.args[1:]) + ([kw["axis"]] if "axis" in kw else [])
        out: list[int] = []
        for a in given:
            if isinstance(a, ast.Constant) and isinstance(a.value, int) and not isinstance(a.value, bool):
                out.append(a.value)
            elif (
                isinstance(a, ast.UnaryOp)
                and isinstance(a.op, ast.USub)
                and isinstance(a.operand, ast.Constant)
                and isinstance(a.operand.value, int)
            ):
                out.append(-a.operand.value)
            else:
                return None
        return out or None

    def index_(self, operand: ast.expr, entries: Sequence[ast.expr], node: ast.Call) -> ast.expr:
        """``operand[entries]``, merged into the operand's own index list when basic. Avoids chained
        subscripts from nested expand_dims/squeeze that no shape resolver could size.
        """
        merged = self.merge_index(operand, entries)
        subscript = ast.Subscript(
            value=operand.value if merged is not None and isinstance(operand, ast.Subscript) else operand,
            slice=index_slot(list(entries if merged is None else merged)),
            ctx=ast.Load(),
        )
        return ast.fix_missing_locations(ast.copy_location(subscript, node))

    def merge_index(self, operand: ast.expr, entries: Sequence[ast.expr]) -> list[ast.expr] | None:
        """``entries`` applied to ``operand``'s own index list, or ``None``.

        numpy basic indexing associates: entries land on the axes the inner subscript left (scalar
        consumes its axis; newaxis inserts size-1 ahead). Only full slices, newaxes and int entries
        qualify.
        """
        if not isinstance(operand, ast.Subscript):
            return None
        inner = slice_axes(operand)
        if not all(is_full_slice(e) or is_newaxis(e) or const_int(e) is not None for e in inner):
            return None
        if sum(1 for e in inner if const_int(e) is None) != sum(1 for e in entries if not is_newaxis(e)):
            return None  # the inner leaves source axes unspelled, so the positions do not line up
        merged: list[ast.expr] = []
        pos = 0
        for axis in inner:
            if const_int(axis) is not None:
                merged.append(axis)
                continue
            while is_newaxis(entries[pos]):
                merged.append(entries[pos])
                pos += 1
            outer = entries[pos]
            pos += 1
            if is_full_slice(outer):
                merged.append(axis)
            elif not is_newaxis(axis):
                merged.append(outer)  # ``x[None][0]`` drops the inserted axis instead
        merged.extend(entries[pos:])
        return merged

    def rewrite_(self, source: str, node: ast.Call) -> ast.expr:
        """The parsed ``source`` at ``node``'s location."""
        return ast.copy_location(ast.parse(source, mode="eval").body, node)


#: Calls whose ``axis`` selects which loop the lowering writes -- an unreadable axis must
#: be refused: reductions would silently reduce over ALL axes, and index ops would fall
#: through to an emittable scalar no-op.
AXIS_STRUCTURAL_FNS = frozenset(REDUCE_FNS) | {
    "cumsum",
    "cumprod",
    "median",
    "count_nonzero",
    "squeeze",
    "expand_dims",
    "flip",
    "roll",
    "take",
    "repeat",
    "diff",
    "sort",
    "argsort",
    "swapaxes",
    "moveaxis",
    "concatenate",
    "stack",
    "split",
    "unique",
    "fft",
    "ifft",
    "fftn",
    "ifftn",
    "rfft",
    "irfft",
}


#: Which positional slot each call puts ``axis`` in (second for most reductions; third for
#: repeat/take/fft, which take a count/index/length first).
AXIS_POSITION: dict[str, int] = {
    "repeat": 2,
    "roll": 2,
    "take": 2,
    "diff": 2,
    "split": 2,
    "swapaxes": 1,
    "unique": 4,
    "fft": 2,
    "ifft": 2,
    "rfft": 2,
    "irfft": 2,
    "fftn": 2,
    "ifftn": 2,
}


def structural_constants(
    parameters: ParameterTable,
    scalars: Mapping[str, object],
    shapes_raw: Mapping[str, str],
    runtime_args: Sequence[str] = (),
) -> dict[str, int]:
    """Preset-constant integers that cannot be a size (absent from every ``init.shapes``
    expression), so folding them into the body is safe: a symbol reaching an extent stays a
    runtime argument because one artifact serves every preset.

    A name in ``runtime_args`` is excluded whatever its manifest default says: the caller
    supplies it, so baking the default in is a miscompile. When such a name is an axis,
    :func:`specialize_runtime_axis` dispatches at run time; as a slice step it is carried
    symbolically.
    """
    extent_names: set[str] = set()
    for shape in shapes_raw.values():
        try:
            parsed = ast.parse(str(shape).strip(), mode="eval")
        except SyntaxError:
            continue
        extent_names.update(n.id for n in walk_nodes(parsed) if isinstance(n, ast.Name))
    runtime = frozenset(runtime_args)
    return {
        name: value
        for name, value in preset_constant_symbols(parameters, scalars).items()
        if name not in extent_names and name not in runtime
    }


def binding_target_leaf_names(fn: ast.FunctionDef) -> frozenset[str]:
    """Every ``Name`` anywhere inside a binding target of ``fn``, so subscript bases and indices count too. Counts
    every binding form (``=``, ``:=``, ``with``/``except ... as``, comprehension targets) so stale manifest constants
    are never folded over a rebinding.
    """
    names: set[str] = set()
    for node in walk_nodes(fn):
        if isinstance(node, ast.Assign):
            targets: list[ast.expr | None] = list(node.targets)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For, ast.AsyncFor, ast.NamedExpr, ast.comprehension)):
            targets = [node.target]
        elif isinstance(node, ast.withitem):
            targets = [node.optional_vars]
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                names.add(node.name)
            continue
        else:
            continue
        names.update(
            leaf.id for tgt in targets if tgt is not None for leaf in walk_nodes(tgt) if isinstance(leaf, ast.Name)
        )
    return frozenset(names)


class FoldConstantSymbols(ast.NodeTransformer):
    """Replace loads of structural constants with literals; a name the body rebinds is left alone
    (rebinding makes it a tuple that ``[0]`` indexes).
    """

    __slots__ = ("const_syms",)

    def __init__(self, const_syms: dict[str, int]) -> None:
        self.const_syms = const_syms

    def apply(self, fn: ast.FunctionDef) -> None:
        """Fold the constants that ``fn`` never rebinds."""
        self.const_syms = {k: v for k, v in self.const_syms.items() if k not in binding_target_leaf_names(fn)}
        self.visit(fn)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """Replace a load of a structural constant with its value."""
        if not isinstance(node.ctx, ast.Load) or node.id not in self.const_syms:
            return node
        return ast.copy_location(ast.Constant(value=self.const_syms[node.id]), node)


def axis_argument(call: ast.Call) -> ast.expr | None:
    """The node sitting in ``call``'s axis slot, or ``None`` when it names no axis (or is not a
    call whose axis picks the loop nest)."""
    name = np_attr_name(call)
    if name not in AXIS_STRUCTURAL_FNS:
        return None
    kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
    slot = AXIS_POSITION.get(name, 1)
    return kw.get("axis") or kw.get("axes") or (call.args[slot] if len(call.args) > slot else None)


def reject_symbolic_axis(fn: ast.FunctionDef) -> None:
    """Refuse a reduction/scan whose axis is present but non-literal (``read_axis_keepdims`` reports it
    as ``None``, same as a full reduction). Runtime axes with a known rank are dispatched instead.
    """
    for node in walk_nodes(fn):
        if not isinstance(node, ast.Call) or np_attr_name(node) not in AXIS_STRUCTURAL_FNS:
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
        axis = axis_argument(node)
        if axis is not None and not is_literal_axis(axis):
            raise NotImplementedError(
                f"{ast.unparse(node)}: axis must be a compile-time integer "
                f"(got {ast.unparse(axis)!r}); the emitted loop nest is chosen by it"
            )
        # keepdims decides the result RANK, and a non-literal one was read as False -- which then
        # broadcast the reduction against the wrong axis.
        keep = kw.get("keepdims")
        if keep is not None and not (isinstance(keep, ast.Constant) and isinstance(keep.value, (bool, int))):
            raise NotImplementedError(
                f"{ast.unparse(node)}: keepdims must be a compile-time constant "
                f"(got {ast.unparse(keep)!r}); it decides the result rank"
            )


def reject_unsupported_slices(fn: ast.FunctionDef) -> None:
    """Refuse the two slice forms the index lowering would silently mis-lower: an unbounded
    non-literal step (a bounded one is lowered) and a negative lower bound. A symbolic step's
    sign is unknown, so only with an upper bound is the positive-stride interpretation forced
    (under a negative step ``lo < hi`` is an empty axis that fails in numpy). A negative
    upper bound is fine (it only shortens the trip count).
    """
    for node in walk_nodes(fn):
        if not isinstance(node, ast.Slice):
            continue
        if node.step is not None and not is_literal_axis(node.step) and node.upper is None:
            raise NotImplementedError(
                f"slice step {ast.unparse(node.step)!r} needs an upper bound or a "
                f"compile-time integer; an unbounded symbolic step has no known "
                f"direction and would be emitted as a forward stride"
            )
        if isinstance(node.lower, ast.UnaryOp) and isinstance(node.lower.op, ast.USub):
            raise NotImplementedError(
                f"negative slice start {ast.unparse(node.lower)!r} is not resolved against "
                f"the axis length; write it as an explicit extent instead"
            )


def is_literal_axis(node: ast.expr) -> bool:
    """A literal axis: an int, a negated int, ``None``, or a tuple/list of those."""
    if isinstance(node, ast.Constant):
        return node.value is None or (isinstance(node.value, int) and not isinstance(node.value, bool))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return is_literal_axis(node.operand)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(is_literal_axis(e) for e in node.elts)
    return False


def np_attr_name(node: ast.Call) -> str | None:
    """``np.sum(...)`` / ``x.sum(...)`` -> ``"sum"``, else ``None``."""
    return node.func.attr if isinstance(node.func, ast.Attribute) else None


#: Ceiling on the rank a runtime axis may dispatch over. The body is duplicated once per axis, and
#: every branch's temporaries are allocated whether or not that branch runs, so the cost is linear
#: in the rank. Past this the refusal -- which names the axis -- is the better answer.
MAX_DISPATCH_RANK = 4


def sequence_length(value: ast.expr, ranks: dict[str, int]) -> int | None:
    """Element count of a compile-time sequence (literal, or ``[<elt>] * <array>.ndim`` repeat), or None."""
    if isinstance(value, (ast.List, ast.Tuple)):
        return len(value.elts)
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Mult):
        for seq, count in ((value.left, value.right), (value.right, value.left)):
            if not isinstance(seq, (ast.List, ast.Tuple)):
                continue
            if isinstance(count, ast.Constant) and isinstance(count.value, int):
                return len(seq.elts) * count.value
            if (
                isinstance(count, ast.Attribute)
                and count.attr == "ndim"
                and isinstance(count.value, ast.Name)
                and count.value.id in ranks
            ):
                return len(seq.elts) * ranks[count.value.id]
    return None


#: Calls whose ``axis`` addresses the RESULT's axes -- one more than the operand's, since the call
#: inserts one. Reading their axis against the operand's rank would size the dispatch one short.
AXIS_INSERTS = frozenset({"expand_dims", "stack"})

#: Structural calls whose first argument is a sequence of arrays (stack/concatenate):
#: rank is read from the elements (one lower) before :data:`AXIS_INSERTS` adds the inserted axis.
SEQUENCE_OPERAND_FNS = frozenset({"stack", "concatenate"})


def axis_index_spaces(fn: ast.FunctionDef, ranks: dict[str, int]) -> dict[int, int]:
    """``id(index node) -> how many axes that index selects among`` for ``x.shape`` and a rank-length
    per-axis list. Decides whether substituting a normalized axis for ``-1`` is legitimate.
    """
    out: dict[int, int] = {}
    bound: dict[str, list[ast.expr]] = {}
    for node in walk_nodes(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            bound.setdefault(node.targets[0].id, []).append(node.value)
    for node in walk_nodes(fn):
        if not isinstance(node, ast.Subscript):
            continue
        base = node.value
        if (
            isinstance(base, ast.Attribute)
            and base.attr == "shape"
            and isinstance(base.value, ast.Name)
            and base.value.id in ranks
        ):
            out[id(node.slice)] = ranks[base.value.id]
        elif isinstance(base, ast.Name) and bound.get(base.id):
            lengths = {sequence_length(v, ranks) for v in bound[base.id]}
            length = lengths.pop() if len(lengths) == 1 else None
            if length is not None:
                out[id(node.slice)] = length
    return out


#: What a dispatch is: the axis ARGUMENT's name, and the RANK of the operand it indexes -- which is
#: also the branch count and what a negative axis resolves against.
AxisChoice = tuple[str, int]


def axis_slot_spaces(fn: ast.FunctionDef, ranks: dict[str, int]) -> dict[int, int | None]:
    """``id(axis node) -> axis count it addresses`` for structural calls in ``fn`` (operand rank plus inserted axis); None when rank unknown."""
    spaces: dict[int, int | None] = {}
    for node in walk_nodes(fn):
        if not isinstance(node, ast.Call):
            continue
        axis = axis_argument(node)
        if axis is None:
            continue
        name = np_attr_name(node)
        operand = expr_rank(node.args[0], ranks) if node.args else None
        if operand is not None and isinstance(node.args[0], (ast.List, ast.Tuple)) and name in SEQUENCE_OPERAND_FNS:
            operand -= 1  # the list literal counts itself as an axis; the elements are the operand
        insert = 1 if name in AXIS_INSERTS else 0
        spaces[id(axis)] = None if operand is None else operand + insert
    return spaces


def helper_call_ranks(
    helper: ast.FunctionDef, call: ast.Call, ranks: dict[str, int]
) -> tuple[list[str], dict[str, int]]:
    """The helper's parameter names and the ranks of its array parameters at ``call`` (and of its locals)."""
    params = [a.arg for a in helper.args.args]
    seeded = {
        param: rank
        for param, arg in zip(params, call.args, strict=False)
        if (rank := expr_rank(arg, ranks)) is not None
    }
    return params, rank_table(helper, seeded)


def parameter_axis_space(helper: ast.FunctionDef, param: str, spaces: dict[int, int | None]) -> int | None:
    """The one axis count ``helper`` reads parameter ``param`` as, or ``None`` if a read is not an
    axis, reads disagree, or none reveals a count.
    """
    uses = [n for n in walk_nodes(helper) if isinstance(n, ast.Name) and n.id == param and isinstance(n.ctx, ast.Load)]
    if not uses or not all(id(u) in spaces for u in uses):
        return None
    counts = {space for u in uses if (space := spaces[id(u)]) is not None}
    return counts.pop() if len(counts) == 1 else None


def helper_axis_arguments(
    fn: ast.FunctionDef, helpers: Mapping[str, ast.FunctionDef], ranks: dict[str, int]
) -> dict[int, tuple[str, int | None]]:
    """``id(argument node) -> (name, axis count)`` for bare names passed to kept helpers as axes
    (count None when the parameter is not read only as an axis).
    """
    found: dict[int, tuple[str, int | None]] = {}
    for node in walk_nodes(fn):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in helpers
            and any(isinstance(arg, ast.Name) for arg in node.args)
        ):
            continue
        helper = helpers[node.func.id]
        params, helper_ranks = helper_call_ranks(helper, node, ranks)
        # An axis slot wins over an index: a name is read as one or the other.
        spaces = {**axis_index_spaces(helper, helper_ranks), **axis_slot_spaces(helper, helper_ranks)}
        for param, arg in zip(params, node.args, strict=False):
            if isinstance(arg, ast.Name):
                found[id(arg)] = (arg.id, parameter_axis_space(helper, param, spaces))
    return found


def runtime_axis_dispatch(
    fn: ast.FunctionDef, scalars: frozenset[str], ranks: dict[str, int], helpers: Mapping[str, ast.FunctionDef]
) -> AxisChoice | None:
    """``(name, rank)`` of the one runtime axis to specialise over, or ``None``.

    Conditions: exactly one name; every use is an axis position or shape/list index (so ``-1``
    and ``rank - 1`` denote the same thing); every use revealing an axis count reveals the same
    one; the kernel writes through its parameters (a returned output promoted from the trailing
    statement would be buried inside a branch). A preset-constant manifest axis is not a
    condition: crossing the ABI means the caller chooses it.
    """
    if any(isinstance(node, ast.Return) and node.value is not None for node in walk_nodes(fn)):
        return None
    axis_spaces = axis_slot_spaces(fn, ranks)
    through_helpers = helper_axis_arguments(fn, helpers, ranks)
    axis_names: OrderedSet[str] = OrderedSet()
    for node in walk_nodes(fn):
        axis = axis_argument(node) if isinstance(node, ast.Call) else None
        if isinstance(axis, ast.Name) and axis.id in scalars:
            axis_names.add(axis.id)
    for name, space in through_helpers.values():
        if name in scalars and space is not None:
            axis_names.add(name)
    if len(axis_names) != 1:
        return None
    name = next(iter(axis_names))
    index_spaces = axis_index_spaces(fn, ranks)
    uses = [n for n in walk_nodes(fn) if isinstance(n, ast.Name) and n.id == name]
    if not all(id(u) in axis_spaces or id(u) in index_spaces or id(u) in through_helpers for u in uses):
        return None
    # An operand whose rank the table does not know reveals nothing and is skipped; one that
    # disagrees is a second rank space and refuses the dispatch.
    counts = {index_spaces[id(u)] for u in uses if id(u) in index_spaces}
    for u in uses:
        space = axis_spaces.get(id(u))
        if space is None and id(u) in through_helpers:
            space = through_helpers[id(u)][1]
            if space is None:
                return None  # a helper that reads the name as something other than an axis
        if space is not None:
            counts.add(space)
    if len(counts) != 1:
        return None
    rank = counts.pop()
    return (name, rank) if 1 <= rank <= MAX_DISPATCH_RANK else None


def specialize_runtime_axis(
    fn: ast.FunctionDef, name: str, rank: int, params: frozenset[str], resolve: Callable[[ast.FunctionDef], None]
) -> None:
    """Emit one specialised body per axis, selected at run time by ``name``.

    Scope is the whole body: temporaries between axis-dependent ops have different shapes per
    axis. Each branch is a clone with the axis substituted then run through the
    structural-axis stage; locals are prefixed per branch. An out-of-range axis matches no
    branch (numpy would raise ``AxisError``; a void kernel writes nothing, matching a raising
    reference).
    """
    branches: list[list[ast.stmt]] = []
    for axis in range(rank):
        clone = copy.deepcopy(fn)
        literal_loads({name: axis}).visit(clone)
        rename = {n: f"__ax{axis}_{n}" for n in binding_target_leaf_names(clone) - params}
        RenameNames(rename).visit(clone)
        ast.fix_missing_locations(clone)
        resolve(clone)
        branches.append(clone.body)
    chain: list[ast.stmt] = []
    for axis in reversed(range(rank)):
        # Both spellings of the same axis share a branch; nothing else may enter one.
        test = ast.BoolOp(
            op=ast.Or(),
            values=[
                ast.Compare(left=name_(name), ops=[ast.Eq()], comparators=[ast.Constant(value=value)])
                for value in (axis, axis - rank)
            ],
        )
        chain = [ast.If(test=test, body=branches[axis], orelse=chain)]
    fn.body = chain
    ast.fix_missing_locations(fn)
