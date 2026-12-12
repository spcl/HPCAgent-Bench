# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Array contraction: an elementwise scratch temporary is recomputed at its read, never stored. Read once, any pure
expression qualifies. Read several times, only a tiny one does (``MAX_RECOMPUTE_OPS``).

Slice fusion leaves every whole-array statement as its own loop nest over its own local, so a NumPy chain such as
``ix_b[:] = ix; g = vol[ix_b, ...]; s = np.sum(w * g, axis=...)`` allocates every intermediate at full size. In
warpx_field_gather each intermediate is ``taps**3 * np_particles`` elements: 2 GiB at one size, 60 GiB at XL, where the
translated C aborts on ``malloc``. Contracting the chain leaves one loop nest that reads the grid and folds the sum.
"""

import ast
import copy
from collections import Counter
from collections.abc import Iterator

from hpcagent_bench.translators.numpyto_common import dtypes
from hpcagent_bench.translators.numpyto_common.ast_build import numpy_attribute, set_field, walk_nodes
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from hpcagent_bench.translators.numpyto_common.lowering.forward_subst import fwd_subst_is_pure
from hpcagent_bench.translators.numpyto_common.numpy_desugar.ssa import ZEROS_MARKER

__all__ = ["contract_elementwise_temporaries"]

#: Real dtypes a ``np.<dtype>(x)`` cast converts to, and a contracted temporary may hold.
REAL_DTYPES = frozenset(
    {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float32", "float64"}
)

#: Fill kinds whose elements exist before the producer writes them: a read outside its range sees them.
FILLED_KINDS = frozenset({"zeros", "zeros_like", "ones", "ones_like", "full", "full_like"})

#: Most operations an expression may have to be recomputed at each of several reads (``pos[i, k] - pos[j, k]`` has 3).
MAX_RECOMPUTE_OPS = 3


def is_cast(call: ast.Call) -> bool:
    """``np.<real dtype>(x)``: a value conversion, pure like the expression it converts."""
    return (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "np"
        and call.func.attr in REAL_DTYPES
        and len(call.args) == 1
        and not call.keywords
    )


class StripCasts(ast.NodeTransformer):
    """Replace every ``np.<dtype>(x)`` by ``x``."""

    __slots__ = ()

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """The converted expression of a cast, the call otherwise."""
        self.generic_visit(node)
        return node.args[0] if is_cast(node) else node


def is_pure(expr: ast.expr) -> bool:
    """Recomputes the same value wherever it is replayed, dtype casts included."""
    return fwd_subst_is_pure(StripCasts().visit(copy.deepcopy(expr)))


def has_call(expr: ast.expr) -> bool:
    """Calls a math function: recomputing it per extra iteration costs more than an index or a product."""
    return any(isinstance(node, ast.Call) and not is_cast(node) for node in walk_nodes(expr))


def stored_names(node: ast.AST) -> set[str]:
    """Names ``node`` may write: assignment and loop targets, subscripted bases, and arrays passed to a call."""
    names: set[str] = set()
    for inner in walk_nodes(node):
        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
            names.add(inner.id)
        elif isinstance(inner, ast.Subscript) and isinstance(inner.ctx, ast.Store):
            base = inner.value
            while isinstance(base, ast.Subscript):
                base = base.value
            if isinstance(base, ast.Name):
                names.add(base.id)
        elif isinstance(inner, ast.Call):
            names.update(arg.id for arg in inner.args if isinstance(arg, ast.Name))
    return names


def is_allocation(stmt: ast.stmt, name: str) -> bool:
    """``name = __hpcagent_bench_zeros__(...)``, the marker a local's declaration stands on."""
    return (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == name
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == ZEROS_MARKER
    )


def producer(stmt: ast.stmt) -> tuple[str, list[str], ast.expr] | None:
    """``(T, loop variables, rhs)`` of a perfect loop nest ``for v0: ... for vk: T[v0, ..., vk] = rhs``."""
    params: list[str] = []
    while isinstance(stmt, ast.For):
        if stmt.orelse or len(stmt.body) != 1 or not isinstance(stmt.target, ast.Name):
            return None
        params.append(stmt.target.id)
        stmt = stmt.body[0]
    if not params or not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)):
        return None
    index = target.slice.elts if isinstance(target.slice, ast.Tuple) else [target.slice]
    if [elt.id if isinstance(elt, ast.Name) else None for elt in index] != params or len(set(params)) != len(params):
        return None
    return target.value.id, params, stmt.value


def blocks(node: ast.AST) -> Iterator[list[ast.stmt]]:
    """Every statement list in ``node``."""
    for inner in walk_nodes(node):
        for field, value in ast.iter_fields(inner):
            if (
                field in ("body", "orelse", "finalbody")
                and isinstance(value, list)
                and value
                and isinstance(value[0], ast.stmt)
            ):
                yield value


def path_to(stmt: ast.AST, target: ast.AST) -> list[ast.AST] | None:
    """The nodes from ``stmt`` down to ``target``, both included."""
    if stmt is target:
        return [stmt]
    for child in ast.iter_child_nodes(stmt):
        found = path_to(child, target)
        if found is not None:
            return [stmt, *found]
    return None


class Substitute(ast.NodeTransformer):
    """Replace each loop variable by its index expression, all at once."""

    __slots__ = ("values",)

    def __init__(self, values: dict[str, ast.expr]) -> None:
        self.values = values

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """The index expression for a loop variable, the name otherwise."""
        value = self.values.get(node.id)
        return copy.deepcopy(value) if value is not None else node


class NameIndex:
    """Every Name mention count and every loaded ``T[...]`` of a tree, kept current as contractions edit the tree, so a
    pass walks the whole tree once instead of once per contraction (quadratic on a network kernel's 100k nodes)."""

    __slots__ = ("loads", "mentions")

    def __init__(self, tree: ast.AST) -> None:
        self.mentions: Counter[str] = Counter()
        self.loads: dict[str, list[ast.Subscript]] = {}
        self.add(tree)

    def add(self, subtree: ast.AST) -> None:
        """Count the names and loads in ``subtree``, now part of the tree."""
        for node in walk_nodes(subtree):
            if isinstance(node, ast.Name):
                self.mentions[node.id] += 1
            elif (
                isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(node.ctx, ast.Load)
            ):
                self.loads.setdefault(node.value.id, []).append(node)

    def remove(self, subtree: ast.AST) -> None:
        """Uncount the names and loads in ``subtree``, cut from the tree."""
        gone: dict[str, set[int]] = {}
        for node in walk_nodes(subtree):
            if isinstance(node, ast.Name):
                self.mentions[node.id] -= 1
            elif (
                isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(node.ctx, ast.Load)
            ):
                gone.setdefault(node.value.id, set()).add(id(node))
        for name, ids in gone.items():
            self.loads[name] = [node for node in self.loads[name] if id(node) not in ids]


def op_count(expr: ast.expr) -> int:
    """Operations ``expr`` evaluates: arithmetic, comparisons, selections and element reads."""
    return sum(
        isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Subscript))
        for node in walk_nodes(expr)
    )


def slice_index(read: ast.Subscript) -> list[ast.expr]:
    """The index expressions of one subscript."""
    return list(read.slice.elts) if isinstance(read.slice, ast.Tuple) else [read.slice]


def read_path(
    block: list[ast.stmt], position: int, read: ast.Subscript, params: list[str], rhs: ast.expr
) -> list[ast.AST] | None:
    """The nodes from the statement after the producer down to ``read`` when ``read`` may recompute ``rhs``
    (one index per loop variable, nothing ``rhs`` reads written in between, no math call multiplied by extra
    loops), else ``None``."""
    subscript = slice_index(read)
    if len(subscript) != len(params) or any(isinstance(elt, ast.Slice) for elt in subscript):
        return None
    later = next(
        (
            (offset, path)
            for offset, other in enumerate(block[position + 1 :], position + 1)
            if (path := path_to(other, read))
        ),
        None,
    )
    if later is None:
        return None
    offset, path = later
    written = set().union(*(stored_names(other) for other in block[position + 1 : offset + 1]))
    if written & (names_read(rhs) - set(params)):
        return None
    # Loops the read sits in and the producer does not: a math call there runs once per extra iteration.
    extra = {node.target.id for node in path if isinstance(node, ast.For) and isinstance(node.target, ast.Name)}
    used = set().union(*(names_read(elt) for elt in subscript))
    if has_call(rhs) and extra - used:
        return None
    return path


def recompute(read: ast.Subscript, parent: ast.AST, params: list[str], rhs: ast.expr, dtype: str | None) -> ast.expr:
    """Replace ``read`` (a child of ``parent``) by ``rhs`` at the read's indices; the replacement."""
    value = Substitute(dict(zip(params, slice_index(read), strict=True))).visit(copy.deepcopy(rhs))
    if dtype is not None and dtypes.is_integer(dtype):
        value = ast.Call(func=numpy_attribute(dtype), args=[value], keywords=[])
    for field, child in ast.iter_fields(parent):
        if child is read:
            set_field(parent, field, value)
        elif isinstance(child, list):
            set_field(parent, field, [value if item is read else item for item in child])
    return value


def contract_at(
    kir: KernelIR, protected: set[str], block: list[ast.stmt], position: int, index: NameIndex
) -> tuple[str, int] | None:
    """Contract the temporary ``block[position]`` produces, if it qualifies: its name and the number of its
    allocations removed ahead of ``position``, or ``None``."""
    found = producer(block[position])
    if found is None:
        return None
    stmt = block[position]
    name, params, rhs = found
    # One shape for its life: a reassigned local is several arrays under one name
    if name in protected or name not in kir.zeros_locals or len(kir.reassign_shapes.get(name, ())) > 1:
        return None
    if kir.zeros_fills.get(name) in FILLED_KINDS or not is_pure(rhs):
        return None
    dtype = kir.local_dtypes.get(name)
    if dtype is not None and dtype not in REAL_DTYPES:
        return None
    allocations = [other for other in block[:position] if is_allocation(other, name)]
    reads = list(index.loads.get(name, []))
    # Every mention is an allocation, the producer's store or a read.
    if not reads or index.mentions[name] != len(allocations) + 1 + len(reads) or name in names_read(rhs):
        return None
    # A temporary read more than once is recomputed at each read: only a tiny expression pays for that.
    if len(reads) > 1 and op_count(rhs) > MAX_RECOMPUTE_OPS:
        return None
    paths = [read_path(block, position, read, params, rhs) for read in reads]
    if any(path is None for path in paths):
        return None
    for gone in (stmt, *allocations):
        index.remove(gone)
    for read, path in zip(reads, paths, strict=True):
        assert path is not None
        index.remove(read)
        index.add(recompute(read, path[-2], params, rhs, dtype))
    block[:] = [other for other in block if other is not stmt and not any(other is a for a in allocations)]
    return name, len(allocations)


def contract_pass(kir: KernelIR, protected: set[str]) -> list[str]:
    """One sweep over every statement list, contracting each temporary that qualifies when the sweep reaches it."""
    index = NameIndex(kir.tree)
    contracted: list[str] = []
    for block in list(blocks(kir.tree)):
        position = 0
        while position < len(block):
            done = contract_at(kir, protected, block, position, index)
            if done is None:
                position += 1
                continue
            name, removed_before = done
            # The producer left ``block[position]``: the next statement now sits there, behind the removed allocations.
            position -= removed_before
            contracted.append(name)
            kir.zeros_locals.pop(name, None)
            kir.zeros_fills.pop(name, None)
            kir.reassign_shapes.pop(name, None)
            kir.local_dtypes.pop(name, None)
            kir.int_locals = [other for other in kir.int_locals if other != name]
    return contracted


def names_read(expr: ast.AST) -> set[str]:
    """Every name ``expr`` loads."""
    return {node.id for node in walk_nodes(expr) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}


def contract_elementwise_temporaries(kir: KernelIR) -> list[str]:
    """Recompute, at its one read, every scratch local a perfect loop nest fills elementwise from a pure
    expression, and drop the local; repeated to a fixed point, so a chain folds into its last consumer.

    A temporary qualifies when it is a function-local scratch array (not a parameter, not filled by its
    constructor, never reshaped), its producer writes ``T[v0, ..., vk]`` at exactly the nest's variables, the
    one read indexes every axis, and nothing the producer read is written before the read. A read in loops the
    producer is not in recomputes the expression per extra iteration; that is allowed only for call-free
    expressions (index arithmetic, products, gathers), so a contraction never multiplies a math call.

    :returns: the contracted names, in order.
    """
    protected = {array.name for array in kir.arrays} | set(kir.input_args)
    contracted: list[str] = []
    while done := contract_pass(kir, protected):
        contracted.extend(done)
    return contracted
