# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Kernel-body canonicalisations every native backend relies on (:func:`native_desugar` and friends)."""

import ast
import copy
from collections.abc import Iterable, Sequence

from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_common.ast_build import (
    ALL_BLOCK_FIELDS,
    const_int,
    map_blocks,
    name_,
    name_ids,
    nested_blocks,
    numpy_attribute,
    numpy_call,
    store_,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.frontend.initialize import FRAMEWORK_DTYPE_ALIASES
from hpcagent_bench.translators.numpyto_common.frontend.none_folding import (
    FoldStaticNoneBranches,
    PeelNoneSeededAccumulators,
    none_compare,
)
from hpcagent_bench.translators.numpyto_common.frontend.shape_arith import literal_axis
from hpcagent_bench.translators.numpyto_common.numpy_desugar import (
    ComplexAccessorToFunc,
    DecomposeRollSlice,
    DropValidationGuards,
    ElementalUfuncToPrimitive,
    FillDiagonalInline,
    SpliceErrstate,
    UfuncOutInline,
    UfuncReduceToReducer,
)
from hpcagent_bench.translators.numpyto_common.subscripts import base_name

__all__ = [
    "ArrayLiteralToFill",
    "FoldParamNoneGuard",
    "FoldSliceLocals",
    "FoldTupleLocals",
    "ListRepeatToFull",
    "NewaxisToNone",
    "NonFiniteNormalizer",
    "SubstituteParamAliases",
    "UnpackedOpenMeshToGrid",
    "array_literal",
    "bare_index_list",
    "drop_dead_slice_bindings",
    "is_num_literal",
    "list_mutated_names",
    "literal_elt_dtype",
    "native_desugar",
    "np_ix_operands",
    "reads_only_as_index",
    "rename_rebound_parameters",
    "single_element_repeat",
    "slice_bound_names",
    "slice_call_args",
    "slice_from_call",
    "strip_framework_dtype_rebinding",
    "version_rebound_locals",
]


def native_desugar(fn: ast.FunctionDef) -> None:
    """Apply the native-backend AST desugars to ``fn`` in place, for the kernel body and every
    kept helper: ``np.newaxis`` -> ``None``; ufunc ``out=`` -> plain assign; rolled sliced
    operands/targets -> bare-name temps; ``z.real``/``.imag``/``.conjugate()``/``.conj()`` ->
    ``np.*`` calls; dropped input-validation guards; static ``None`` folds with dead-branch DCE;
    ``np.array`` literals -> allocation + element stores (:class:`ArrayLiteralToFill`);
    ``try/except:`` -> body; ``np.expand_dims`` / ``np.swapaxes`` -> indexing forms;
    ``[K] * extent`` -> ``np.full``; ``with np.errstate`` -> body; slice-object locals -> real
    ``ast.Slice``; ``None``-seeded first-iteration toggles -> :class:`PeelNoneSeededAccumulators`.
    """
    UfuncReduceToReducer().visit(fn)  # np.add.reduce -> np.sum before the elementwise-ufunc desugars
    NewaxisToNone().visit(fn)
    UfuncOutInline().visit(fn)
    FillDiagonalInline().visit(fn)
    DecomposeRollSlice().visit(fn)
    ComplexAccessorToFunc().visit(fn)
    ElementalUfuncToPrimitive().visit(fn)
    DropValidationGuards().visit(fn)
    FoldStaticNoneBranches().visit(fn)
    PeelNoneSeededAccumulators().visit(fn)
    ListRepeatToFull().visit(fn)
    ArrayLiteralToFill().visit(fn)
    SpliceErrstate().visit(fn)
    FoldSliceLocals().apply(fn)
    ast.fix_missing_locations(fn)


class FoldSliceLocals:
    """Inline a local bound to a ``slice(...)`` object into the subscripts that use it, and drop
    the dead bindings.

    The walk is ordered per block: a use is rewritten with the binding live before it; a use
    preceding every binding (previous loop iteration) is left alone.
    """

    __slots__ = ()

    def apply(self, fn: ast.FunctionDef) -> None:
        """Inline the function's slice locals and drop their dead bindings."""
        folded = self.walk_(fn.body, {})
        if folded:
            drop_dead_slice_bindings(fn, folded)

    def walk_(self, body: Sequence[ast.stmt], live: dict[str, ast.Slice]) -> set[str]:
        """Rewrite ``body`` in order against ``live``; return every name folded anywhere below."""
        folded: set[str] = set()
        for stmt in body:
            binding = None
            bound = slice_binding_target(stmt)
            if bound is not None and isinstance(bound[1], ast.Call):
                binding = (bound[0], slice_from_call(bound[1]))
            elif bound is not None and isinstance(bound[1], ast.Name) and bound[1].id in live:
                # ``iz_sl = in_slice``: an inlined helper that returns its window hands it to the
                # caller's name through a plain copy, which binds the same window.
                folded.add(bound[1].id)
                binding = (bound[0], live[bound[1].id])
            else:
                folded |= self.rewrite_uses(stmt, live)
            blocks = nested_blocks(stmt)
            for nested in blocks:
                folded |= self.walk_(nested, dict(live))
            # A window bound inside a branch or loop body may or may not be the one live after it,
            # so forget the name entirely rather than fold the enclosing binding into a use the
            # inner one would have owned.
            for nested in blocks:
                for name in slice_bound_names(nested):
                    live.pop(name, None)
            if binding is not None:
                live[binding[0]] = binding[1]
        return folded

    def rewrite_uses(self, stmt: ast.stmt, live: dict[str, ast.Slice]) -> set[str]:
        """Substitute every live window into this statement's own index slots; nested blocks are skipped
        (revisited with their own live map).
        """
        folded: set[str] = set()
        nested = {id(n) for blk in nested_blocks(stmt) for st in blk for n in walk_nodes(st)}
        for node in walk_nodes(stmt):
            if id(node) in nested or not isinstance(node, ast.Subscript):
                continue
            slots = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            new_slots: list[ast.expr] = []
            for slot in slots:
                if isinstance(slot, ast.Name) and slot.id in live:
                    folded.add(slot.id)
                    new_slots.append(ast.copy_location(copy.deepcopy(live[slot.id]), slot))
                else:
                    new_slots.append(slot)
            if isinstance(node.slice, ast.Tuple):
                node.slice.elts = new_slots
            else:
                node.slice = new_slots[0]
        return folded


def slice_bound_names(body: Sequence[ast.stmt]) -> set[str]:
    """Every name that may be bound to a window anywhere inside ``body``, nested blocks included."""
    return {bound[0] for stmt in body for node in walk_nodes(stmt) if (bound := slice_binding_target(node)) is not None}


def slice_binding_target(node: ast.AST) -> tuple[str, ast.expr] | None:
    """``(name, value)`` when ``node`` may bind a window to ``name``: ``name = slice(...)``, or
    ``name = other`` (a copy, which binds a window when ``other`` holds one)."""
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
        return None
    if isinstance(node.value, ast.Name) or slice_call_args(node.value) is not None:
        return node.targets[0].id, node.value
    return None


def slice_call_args(value: ast.expr) -> list[ast.expr] | None:
    """The argument list of a builtin ``slice(...)`` call, else ``None``."""
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "slice"
        and not value.keywords
        and 1 <= len(value.args) <= 3
    ):
        return list(value.args)
    return None


def slice_from_call(call: ast.Call) -> ast.Slice:
    """``slice(stop)`` / ``slice(start, stop[, step])`` -> the equivalent ``ast.Slice``."""
    args = list(call.args)

    def drop(e: ast.expr | None) -> ast.expr | None:
        """A ``None`` bound is an ABSENT bound: ``slice(None, n)`` is ``[:n]``."""
        return None if e is None or (isinstance(e, ast.Constant) and e.value is None) else e

    lower: ast.expr | None = None
    step: ast.expr | None = None
    if len(args) == 1:
        upper: ast.expr | None = args[0]
    else:
        lower, upper = args[0], args[1]
        step = args[2] if len(args) > 2 else None
    return ast.Slice(lower=drop(lower), upper=drop(upper), step=drop(step))


def drop_dead_slice_bindings(fn: ast.FunctionDef, folds: set[str]) -> None:
    """Remove ``name = slice(...)`` statements whose name no longer has a Load use.

    A surviving binding is not harmless: the backends have no slice object at all, so it would be
    emitted as an unsupported call rather than quietly ignored.
    """
    dropped = True

    def prune(body: Sequence[ast.stmt]) -> list[ast.stmt]:
        nonlocal dropped
        out: list[ast.stmt] = []
        for stmt in body:
            map_blocks(stmt, prune, ALL_BLOCK_FIELDS)
            bound = slice_binding_target(stmt)
            if (
                bound is not None
                and bound[0] in folds
                and bound[0] not in live
                and (not isinstance(bound[1], ast.Name) or bound[1].id in folds)
            ):
                dropped = True
                continue
            out.append(stmt)
        return out

    # A dropped copy ``iz_sl = in_slice`` was the last reader of the window it copied: repeat until none is left.
    while dropped:
        dropped = False
        live = {
            n.id for n in walk_nodes(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in folds
        }
        fn.body = prune(fn.body)


class ListRepeatToFull(ast.NodeTransformer):
    """``[K] * <extent>`` -> ``np.full((<extent>,), K)``. Only the single-element repeat; a longer
    literal is a repeating pattern and an appended/popped list is a different data structure.
    """

    __slots__ = ("mutated",)

    def __init__(self) -> None:
        self.mutated: frozenset[str] = frozenset()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        """Note the function's mutated lists, then rewrite its list repeats."""
        self.mutated = list_mutated_names(node)
        self.generic_visit(node)
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        """Rewrite ``[K] * n`` bound to an unmutated name as ``np.full``."""
        self.generic_visit(node)
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            return node
        if node.targets[0].id in self.mutated:
            return node
        fill = single_element_repeat(node.value)
        if fill is None:
            return node
        elt, count = fill
        # numpy types the fill from the value, so an int fill is an INTEGER buffer. Left implicit
        # the backends default it to double, and nqueens' bitmask stack came out as ``double | int``
        # -- rejected by gcc, and meaningless if it had compiled.
        dtype = "int64" if isinstance(elt.value, int) else "float64"
        node.value = ast.Call(
            func=numpy_attribute("full"),
            args=[ast.Tuple(elts=[count], ctx=ast.Load()), elt],
            keywords=[
                ast.keyword(
                    arg="dtype",
                    value=numpy_attribute(dtype),
                )
            ],
        )
        return node


def single_element_repeat(value: ast.expr) -> tuple[ast.Constant, ast.expr] | None:
    """``([K] | (K,)) * <extent>`` -> ``(K, <extent>)``, else ``None``. ``K`` must be a numeric
    literal: a repeat of a mutable or symbolic element is not a fill."""
    if not (isinstance(value, ast.BinOp) and isinstance(value.op, ast.Mult)):
        return None
    for seq, count in ((value.left, value.right), (value.right, value.left)):
        if not isinstance(seq, (ast.List, ast.Tuple)) or len(seq.elts) != 1:
            continue
        elt = seq.elts[0]
        if isinstance(elt, ast.Constant) and isinstance(elt.value, (int, float)) and not isinstance(elt.value, bool):
            return elt, count
    return None


class ArrayLiteralToFill(ast.NodeTransformer):
    """``ia = np.array([i0, i1])`` -> allocation plus one store per element, since backends have
    no array constructor. Element dtype comes from an explicit ``dtype=``, from all-literal
    elements (numpy's rule), or int64 when the name is read only as a subscript index;
    otherwise the call and its refusal are kept.
    """

    __slots__ = ("fn",)

    def __init__(self) -> None:
        self.fn: ast.FunctionDef | None = None

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        """Rewrite the function's array literals."""
        self.fn = node
        self.generic_visit(node)
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | list[ast.stmt]:
        """Rewrite an array literal assignment into an allocation and one store per element."""
        if self.fn is None or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            return node
        name = node.targets[0].id
        parsed = array_literal(node.value) or bare_index_list(self.fn, node.value, name)
        if parsed is None:
            return node
        elts, dtype = parsed
        if dtype is None:
            attr = literal_elt_dtype(elts)
            if attr is None and reads_only_as_index(self.fn, name):
                attr = "int64"
            if attr is None:
                return node
            dtype = numpy_attribute(attr)
        alloc = ast.Assign(
            targets=[store_(name)],
            value=ast.Call(
                func=numpy_attribute("empty"),
                args=[ast.Tuple(elts=[ast.Constant(value=len(elts))], ctx=ast.Load())],
                keywords=[ast.keyword(arg="dtype", value=dtype)],
            ),
        )
        stores = [
            ast.Assign(
                targets=[ast.Subscript(value=name_(name), slice=ast.Constant(value=k), ctx=ast.Store())],
                value=elt,
            )
            for k, elt in enumerate(elts)
        ]
        return [ast.copy_location(stmt, node) for stmt in (alloc, *stores)]


def array_literal(value: ast.expr) -> tuple[list[ast.expr], ast.expr | None] | None:
    """``np.array([e0, ...])`` with optional ``dtype=`` -> ``([e0, ...], dtype)``, else None (other kwargs, nested/starred elements refuse)."""
    if not (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "array"
        and is_numpy_module(value.func.value)
    ):
        return None
    if len(value.args) != 1 or not isinstance(value.args[0], (ast.List, ast.Tuple)) or not value.args[0].elts:
        return None
    if any(kw.arg != "dtype" for kw in value.keywords):
        return None
    elts = list(value.args[0].elts)
    if any(isinstance(elt, (ast.List, ast.Tuple, ast.Starred)) for elt in elts):
        return None
    return elts, next((kw.value for kw in value.keywords if kw.arg == "dtype"), None)


def bare_index_list(fn: ast.FunctionDef, value: ast.expr, name: str) -> tuple[list[ast.expr], None] | None:
    """``corners = [n0, n1, n2, n3]`` read only through a subscript index slot (same as
    ``np.array``). Excludes tuples (multi-axis index) and mutated lists.
    """
    if not isinstance(value, ast.List) or not value.elts:
        return None
    if any(isinstance(e, (ast.List, ast.Tuple, ast.Starred)) for e in value.elts):
        return None
    if name in list_mutated_names(fn) or not reads_only_as_index(fn, name):
        return None
    return list(value.elts), None


def is_num_literal(node: ast.expr) -> bool:
    """A numeric literal, negated or not. ``True``/``False`` are ints to Python but a bool list is
    a mask, not a number, so they are excluded."""
    inner = node.operand if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) else node
    return (
        isinstance(inner, ast.Constant) and isinstance(inner.value, (int, float)) and not isinstance(inner.value, bool)
    )


def literal_elt_dtype(elts: Sequence[ast.expr]) -> str | None:
    """The buffer type an all-literal element list gives, following numpy: every element an int ->
    ``int64``, any of them a float -> ``float64``. ``None`` when an element is not a literal."""
    if all(const_int(elt) is not None for elt in elts):
        return "int64"
    if all(is_num_literal(elt) for elt in elts):
        return "float64"
    return None


def reads_only_as_index(fn: ast.FunctionDef, name: str) -> bool:
    """Every read of ``name`` is inside a subscript index expression, so it is an index vector
    (int64 elements and type). Any other read claims nothing.
    """
    indexed: OrderedSet[int] = OrderedSet()
    for node in walk_nodes(fn):
        if isinstance(node, ast.Subscript):
            indexed.update(id(inner) for inner in walk_nodes(node.slice))
    reads = [n for n in walk_nodes(fn) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]
    return bool(reads) and all(id(n) in indexed for n in reads)


def list_mutated_names(fn: ast.FunctionDef) -> frozenset[str]:
    """Names the body treats as a growable list -- ``append`` / ``pop`` / ``insert`` / ``extend``
    / ``remove``, or a target of ``+=``. An array cannot stand in for any of those."""
    names: set[str] = set()
    for node in walk_nodes(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("append", "pop", "insert", "extend", "remove")
            and isinstance(node.func.value, ast.Name)
        ):
            names.add(node.func.value.id)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return frozenset(names)


def rename_rebound_parameters(fn: ast.FunctionDef, inputs: frozenset[str]) -> None:
    """``x = <expr>`` on an input array parameter rebinds a local; rename it so the emitter cannot
    alias the parameter (in-place ``x[:] = ...`` and output params are excluded).
    """
    # A rebinding inside a loop/branch/unpack has no single cut point (next iteration reads the
    # same name), so the function works on its own copy of the parameter from entry on.
    top_level = {
        id(s.targets[0])
        for s in fn.body
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
    }
    in_place = {id(node.target) for node in walk_nodes(fn) if isinstance(node, ast.AugAssign)}
    carried = sorted(
        {
            node.id
            for node in walk_nodes(fn)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id in inputs
            and id(node) not in top_level
            and id(node) not in in_place
        }
    )
    if carried:
        own = {name: f"__rb_{name}" for name in carried}
        for node in walk_nodes(fn):
            if isinstance(node, ast.Name) and node.id in own:
                node.id = own[node.id]
        first = fn.body[0] if fn.body else None
        docstring = int(isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant))
        fn.body[docstring:docstring] = [
            ast.Assign(targets=[store_(own[name])], value=numpy_call("copy", [name_(name)])) for name in carried
        ]
        inputs = inputs - frozenset(carried)
    # A TOP-LEVEL rebinding is renamed from its assignment on: reads before it see the parameter.
    rebound = [
        s.targets[0].id
        for s in fn.body
        if isinstance(s, ast.Assign)
        and len(s.targets) == 1
        and isinstance(s.targets[0], ast.Name)
        and s.targets[0].id in inputs
    ]
    if not rebound:
        ast.fix_missing_locations(fn)
        return
    renamed = {name: f"__rb_{name}" for name in rebound}
    bound: set[str] = set()

    def rewrite_loads(node: ast.AST) -> None:
        for sub in walk_nodes(node):
            if isinstance(sub, ast.Name) and sub.id in bound:
                sub.id = renamed[sub.id]

    for stmt in fn.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in renamed
        ):
            rewrite_loads(stmt.value)  # the RHS reads the OLD binding, renamed only if already rebound
            bound.add(stmt.targets[0].id)
            stmt.targets[0].id = renamed[stmt.targets[0].id]
            continue
        rewrite_loads(stmt)
    ast.fix_missing_locations(fn)


def version_rebound_locals(fn: ast.FunctionDef, skip: frozenset[str]) -> None:
    """Give each top-level rebinding of a local its own name, so one name never carries two shapes.

    Only a rebinding at function-body top level, and only for a name nothing inside a nested
    block binds (a loop-carried rebinding is one storage and must stay one name).
    """
    counts: dict[str, int] = {}
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            counts[stmt.targets[0].id] = counts.get(stmt.targets[0].id, 0) + 1
    nested: set[str] = set()
    for stmt in fn.body:
        if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.Try)):
            for sub in walk_nodes(stmt):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                    nested.add(sub.id)
    # Rename only a name whose SHAPE is asked for: otherwise a second name costs the in-out
    # helper ABI (aliasing the argument gains a second descriptor and ``restrict``).
    shape_read = {
        base
        for node in walk_nodes(fn)
        if isinstance(node, ast.Attribute) and node.attr == "shape" and (base := base_name(node.value))
    }
    # A name that sizes a local allocation is rebound-sensitive: ``resolve_array_ref`` answers
    # with the allocation's source text, re-resolved in whatever scope it lands (a running
    # concatenation width rebound per layer would apply growth twice).
    shape_read |= {
        sub.id
        for node in walk_nodes(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("zeros", "empty", "ones", "full")
        and node.args
        for sub in walk_nodes(node.args[0])
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }
    targets = {n for n, c in counts.items() if c > 1 and n not in nested and n not in skip and n in shape_read}
    if not targets:
        return
    seen: dict[str, int] = {}
    live: dict[str, str] = {}

    def rewrite_loads(node: ast.AST) -> None:
        for sub in walk_nodes(node):
            if isinstance(sub, ast.Name) and sub.id in live:
                sub.id = live[sub.id]

    for stmt in fn.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in targets
        ):
            name = stmt.targets[0].id
            rewrite_loads(stmt.value)  # the RHS reads the PREVIOUS version
            seen[name] = seen.get(name, 0) + 1
            if seen[name] > 1:
                live[name] = f"{name}__s{seen[name]}"
                stmt.targets[0].id = live[name]
            continue
        rewrite_loads(stmt)
    ast.fix_missing_locations(fn)


class NonFiniteNormalizer(ast.NodeTransformer):
    """Canonicalise IEEE infinity/NaN spellings (``math.inf``/``nan``, ``float('inf'|'-inf'|'nan')``)
    to ``np.inf``/``np.nan`` and ``math.pi``/``math.e`` to ``np.pi``/``np.e``, the one form every
    backend lowers.
    """

    __slots__ = ()

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        """Respell ``math.inf``, ``nan``, ``pi`` and ``e`` as their NumPy attributes."""
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "math" and node.attr in ("inf", "nan", "pi", "e"):
            return ast.copy_location(numpy_attribute(node.attr), node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Respell ``float("inf")`` and ``float("nan")`` as ``np.inf`` and ``np.nan``."""
        self.generic_visit(node)
        if not (
            isinstance(node.func, ast.Name)
            and node.func.id == "float"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            return node
        s = node.args[0].value.strip().lower()
        if s in ("inf", "+inf", "infinity", "+infinity"):
            return ast.copy_location(numpy_attribute("inf"), node)
        if s in ("-inf", "-infinity"):
            return ast.copy_location(ast.UnaryOp(op=ast.USub(), operand=numpy_attribute("inf")), node)
        if s == "nan":
            return ast.copy_location(numpy_attribute("nan"), node)
        return node


class FoldParamNoneGuard(ast.NodeTransformer):
    """Fold ``if <param> is None`` / ``is not None`` guards on a kernel parameter (always supplied
    across the ABI): ``is None`` false, ``is not None`` true.
    """

    __slots__ = ("params",)

    def __init__(self, params: Iterable[str]) -> None:
        self.params = set(params)

    def verdict(self, test: ast.expr) -> bool | None:
        """``True`` / ``False`` for a decidable ``<param> is[ not] None``, else
        ``None`` (not foldable)."""
        decoded = none_compare(test)
        if decoded is None or decoded[0] not in self.params:
            return None
        return not decoded[1]  # IsNot -> True, Is -> False

    def visit_If(self, node: ast.If) -> ast.stmt | list[ast.stmt]:
        """Replace a decided parameter None-guard with the branch it takes."""
        self.generic_visit(node)
        v = self.verdict(node.test)
        if v is True:
            return node.body
        if v is False:
            return node.orelse
        return node


class SubstituteParamAliases(ast.NodeTransformer):
    """Replace whole-array ``local = <param>`` aliases with the parameter, preserving shared-buffer
    write semantics and avoiding a copy. Fires only when the RHS is a parameter, the LHS is not,
    and the LHS is bound exactly once in the whole function.
    """

    __slots__ = ("params", "subst")

    def __init__(self, params: Iterable[str]) -> None:
        self.params = set(params)
        self.subst: dict[str, str] = {}

    def collect(self, fn: ast.FunctionDef) -> None:
        """Collect the whole-array aliases of parameters that are bound once."""
        # Census over the WHOLE function: a name rebound inside a for/while/if is still rebound.
        # Folding a locally bound and nested-rebound name onto an aliased parameter collapses
        # distinct quantities (including shape symbols). A Store context covers every binding form.
        bare_binds: dict[str, int] = {}
        for node in walk_nodes(fn):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bare_binds[node.id] = bare_binds.get(node.id, 0) + 1
        # Every ``local = param`` statement counts, at any depth: inlining a helper into a time-step loop
        # leaves its ``f = field`` aliases inside the loop body, and a copy there loses the helper's
        # in-place writes (fv3_dycore's corner fills never reached ``q``).
        for s in walk_nodes(fn):
            if (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
                and isinstance(s.value, ast.Name)
                and s.value.id in self.params
                and s.targets[0].id not in self.params
                and bare_binds.get(s.targets[0].id) == 1
                # ...and the ALIASED parameter is never rebound either. Substituting an alias of
                # a rebound name re-reads it at the USE site instead of the BIND site:
                # ``original_x = x; x = x * s; x = x + original_x`` became ``x*s + x*s``.
                and not bare_binds.get(s.value.id)
            ):
                self.subst[s.targets[0].id] = s.value.id

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | None:
        """Drop a self-assignment or a collected alias assignment."""
        # Drop a no-op self-assignment ``x = x``: copying it into a fresh buffer would split
        # reads/writes off the real parameter.
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Name)
            and node.targets[0].id == node.value.id
        ):
            return None
        # Drop the ``local = param`` alias statement itself (checked BEFORE
        # generic_visit renames its target).
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in self.subst
            and isinstance(node.value, ast.Name)
            and node.value.id == self.subst[node.targets[0].id]
        ):
            return None
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """Replace an alias with its parameter."""
        if node.id in self.subst:
            return ast.copy_location(ast.Name(id=self.subst[node.id], ctx=node.ctx), node)
        return node


class NewaxisToNone(ast.NodeTransformer):
    """Rewrite ``np.newaxis`` (Attribute) into the literal ``None``
    constant so the rest of the pipeline only has to recognise one
    form. Both lower to a length-1 axis insertion at scalarisation
    time."""

    __slots__ = ()

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        """Rewrite ``np.newaxis`` as ``None``."""
        self.generic_visit(node)
        if is_numpy_module(node.value) and node.attr == "newaxis":
            return ast.Constant(value=None)
        return node


class UnpackedOpenMeshToGrid(ast.NodeTransformer):
    """``gx, gy, gz = np.ix_(a, b, c)`` and ``A[gx, gy, gz]`` -> ``grid = np.ix_(a, b, c)`` and
    ``A[grid]``, so lowering sees one mesh name.
    """

    __slots__ = ("grids",)

    def __init__(self) -> None:
        self.grids: dict[tuple[str, ...], str] = {}

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        """Bind an unpacked ``np.ix_`` to one grid name."""
        target = node.targets[0] if len(node.targets) == 1 else None
        operands = np_ix_operands(node.value)
        names = name_ids(target.elts) if isinstance(target, ast.Tuple) else None
        if names is not None and operands is not None and len(operands) == len(names):
            grid = self.grids.setdefault(names, "_".join(names))
            return ast.copy_location(ast.Assign(targets=[store_(grid)], value=node.value), node)
        return self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Index with the grid name where the subscript names the unpacked mesh."""
        self.generic_visit(node)
        index = node.slice
        names = name_ids(index.elts) if isinstance(index, ast.Tuple) else None
        if names is not None:
            grid = self.grids.get(names)
            if grid is not None:
                node.slice = name_(grid)
        return node


def np_ix_operands(value: ast.expr) -> list[ast.expr] | None:
    """The index arrays of an ``np.ix_(a, b, c)`` call, else ``None``."""
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "ix_"
        and is_numpy_module(value.func.value)
        and value.args
        and not value.keywords
    ):
        return list(value.args)
    return None


class FoldTupleLocals(ast.NodeTransformer):
    """Inline tuple-valued local bindings and fold tuple concatenation.

    A backend has no runtime tuple type, but shape tuples such as ``grid = (n1, n2, n3)`` are
    compile-time values: substitute the tuple-valued local into its uses and fold
    ``(a, b) + (c,)`` concatenation so ``reshape`` sees an ordinary shape tuple.

    Conservative: only a ``name = <Tuple>`` bound exactly once, not a parameter, whose elements
    do not change under a loop variable or a rebinding, is inlined.
    """

    __slots__ = ("params", "subst")

    def __init__(self, params: Iterable[str]) -> None:
        self.params = set(params)
        self.subst: dict[str, ast.Tuple] = {}

    def collect(self, fn: ast.FunctionDef) -> None:
        """Collect the tuple locals that are bound once and are not loop variables."""
        loop_vars = {
            n.id
            for node in walk_nodes(fn)
            if isinstance(node, (ast.For, ast.comprehension))
            for n in walk_nodes(node.target)
            if isinstance(n, ast.Name)
        }
        binds: dict[str, int] = {}
        for s in walk_nodes(fn):
            if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                binds[s.targets[0].id] = binds.get(s.targets[0].id, 0) + 1
        for s in walk_nodes(fn):
            if not (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
                and isinstance(s.value, ast.Tuple)
                and s.targets[0].id not in self.params
                and binds.get(s.targets[0].id) == 1
            ):
                continue
            if any(n.id in loop_vars for n in walk_nodes(s.value) if isinstance(n, ast.Name)):
                continue
            # An element keeps its value only when it is bound at most ONCE here, a parameter counting
            # as one binding: otherwise the inline re-reads it at the use site with a value the tuple
            # never held (``shp = (n, m)`` then ``n = n * 2``).
            if any(
                binds.get(n.id, 0) + (n.id in self.params) > 1 for n in walk_nodes(s.value) if isinstance(n, ast.Name)
            ):
                continue
            self.subst[s.targets[0].id] = s.value

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | None:
        """Drop the binding of a folded tuple local."""
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in self.subst
            and isinstance(node.value, ast.Tuple)
        ):
            return None
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """Replace a load of a folded tuple local with its tuple."""
        repl = self.subst.get(node.id)
        if repl is not None and isinstance(node.ctx, ast.Load):
            return ast.copy_location(copy.deepcopy(repl), node)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        """Fold the concatenation of two tuple literals."""
        self.generic_visit(node)
        if isinstance(node.op, ast.Add) and isinstance(node.left, ast.Tuple) and isinstance(node.right, ast.Tuple):
            return ast.copy_location(ast.Tuple(elts=[*node.left.elts, *node.right.elts], ctx=ast.Load()), node)
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """``shp[-1]`` on a literal the substitution just produced -> that element, so inlining does not
        replace a tuple local with a tuple expression.
        """
        self.generic_visit(node)
        if not isinstance(node.value, ast.Tuple):
            return node
        axis = literal_axis(node.slice)
        if axis is None or axis >= len(node.value.elts) or axis < -len(node.value.elts):
            return node
        return ast.copy_location(copy.deepcopy(node.value.elts[axis]), node)


def strip_framework_dtype_rebinding(fn: ast.FunctionDef) -> None:
    """Drop a reference's call-time rebinding ``np_float = framework.np_float``: the name is
    resolved as a dtype name by the precision pass, and the attribute access is unemittable.
    """
    keep = []
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign):
            targets: list[ast.expr] = []
            for t in stmt.targets:
                targets.extend(t.elts if isinstance(t, ast.Tuple) else [t])
            values = stmt.value.elts if isinstance(stmt.value, ast.Tuple) else [stmt.value]
            if (
                targets
                and all(isinstance(t, ast.Name) and t.id in FRAMEWORK_DTYPE_ALIASES for t in targets)
                and all(isinstance(v, ast.Attribute) and v.attr in FRAMEWORK_DTYPE_ALIASES for v in values)
            ):
                continue
        keep.append(stmt)
    fn.body = keep
