# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Harvest local array shapes from constructor assignments."""

import ast
from collections.abc import Sequence
from types import NotImplementedType

from hpcagent_bench.translators.numpyto_common.ast_build import SubstituteLoads, reads_any, walk_nodes
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module, numpy_submodule_attr
from hpcagent_bench.translators.numpyto_common.frontend import collect_inlined_scalar_defs, dtype_from_constructor
from hpcagent_bench.translators.numpyto_common.lib_nodes.dims import (
    DIM_IDENT_RE,
    NP_ZEROS_ALIASES,
    SHAPE_READ_RE,
    shape_exprs_equal,
    substitute_dim_aliases,
)
from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import (
    broadcast_children,
    extent_is_scalar,
    iter_extent_of,
)
from hpcagent_bench.translators.numpyto_common.lowering.mathfuncs import NP_ELEMENTWISE
from hpcagent_bench.translators.numpyto_common.lowering.shape_reads import resolve_shape_token

__all__ = [
    "UNHANDLED",
    "branch_pin_",
    "collect_dim_aliases",
    "counted_constructor_shape",
    "ctor_shape_arg",
    "harvest_assign",
    "harvest_local_shapes",
    "harvest_np_call",
    "harvest_transpose",
    "harvest_zeros_like",
    "is_scalar_helper_call",
    "optional_constructor",
    "shapes_agree_under",
    "substitute_ints",
]


def branch_pin_(stmt: ast.stmt) -> tuple[dict[str, int], bool]:
    """The zero-pin an ``if`` puts on one of its two sides, and whether that side is taken.

    Handles a bare name, ``name != 0``, ``name == 0`` and ``name > 0`` (false side zero because an
    extent knob is non-negative); empty pin otherwise.
    """
    if not isinstance(stmt, ast.If):
        return {}, False
    test = stmt.test
    if isinstance(test, ast.Name):
        return {test.id: 0}, False
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, ast.Name)):
        return {}, False
    right = test.comparators[0]
    if not (isinstance(right, ast.Constant) and not isinstance(right.value, bool) and right.value == 0):
        return {}, False
    op = test.ops[0]
    if isinstance(op, (ast.NotEq, ast.Gt)):
        return {test.left.id: 0}, False
    if isinstance(op, ast.Eq):
        return {test.left.id: 0}, True
    return {}, False


def substitute_ints(token: str, values: dict[str, int]) -> str:
    """``token`` with each named scalar replaced by its assumed integer value."""

    constants = {name: ast.Constant(value=value) for name, value in values.items()}
    return ast.unparse(ast.fix_missing_locations(SubstituteLoads(constants).visit(ast.parse(token, mode="eval").body)))


def shapes_agree_under(
    known: tuple[str, ...],
    candidate: tuple[str, ...],
    assume: dict[str, int],
    aliases: dict[str, str],
    shapes: dict[str, tuple[str, ...]],
) -> bool:
    """Whether two shape token tuples agree once ``assume`` is substituted. The pin goes in first,
    then ``aliases`` (the pinned scalar may itself be an alias).
    """
    return all(
        shape_exprs_equal(
            substitute_dim_aliases(substitute_ints(a, assume), aliases, shapes),
            substitute_dim_aliases(substitute_ints(b, assume), aliases, shapes),
        )
        for a, b in zip(known, candidate, strict=False)
    )


def ctor_shape_arg(call: ast.Call) -> ast.expr | None:
    """Return the shape argument of an array constructor call
    (``np.zeros/empty/ones/ndarray(...)``): the first positional arg, or the
    ``shape=`` keyword when there is none (``np.ndarray(shape=(nlev, klon))`` --
    cloudsc's local declarations)."""
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "shape":
            return kw.value
    return None


def is_scalar_helper_call(node: ast.expr, scalar_helpers: set[str] | None) -> bool:
    """Whether ``node`` calls a helper emitted as a by-value scalar function (rank 0 regardless of
    arguments; otherwise the extent falls back to argument broadcast).
    """
    return (
        scalar_helpers is not None
        and isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in scalar_helpers
    )


def harvest_local_shapes(
    tree: ast.AST,
    shape_table: dict[str, tuple[str, ...]],
    dtype_table: dict[str, str] | None = None,
    scalar_helpers: set[str] | None = None,
) -> None:
    """Pre-scan the body for ``name = np.<alloc>(...)`` and seed the shape table with inferred
    output shapes (constructor-like calls with deterministic output shape from args). Runs
    before LibNodeRewriter so downstream passes see e.g. ``Q``'s shape at ``Q[:, k]``. Also
    fills ``dtype_table`` from the constructor's ``dtype=`` kwarg when given.

    A ``Name = Name`` alias waits until its source resolves, repeating the walk while new
    names resolve, so an expression reading an alias never takes the lower-rank operand's
    shape; one final walk answers unresolvable aliases.
    """
    aliased = alias_targets(tree)
    if aliased:
        while True:
            known = (len(shape_table), len(dtype_table or ()))
            harvest_walk(tree, shape_table, dtype_table, scalar_helpers, aliased - shape_table.keys())
            if (len(shape_table), len(dtype_table or ())) == known:
                break
    harvest_walk(tree, shape_table, dtype_table, scalar_helpers, frozenset())


def alias_targets(tree: ast.AST) -> frozenset[str]:
    """Every name ``tree`` binds by a ``Name = Name`` alias, which :func:`harvest_walk` resolves only after its walk."""
    return frozenset(
        stmt.targets[0].id
        for stmt in walk_nodes(tree)
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(optional_constructor(stmt.value), ast.Name)
    )


def waiting_closure(tree: ast.AST, waiting: frozenset[str]) -> frozenset[str]:
    """``waiting`` plus every name assigned from an expression that reads a waiting name, transitively. An
    expression over such a name (``slot = np.arange(M_1)`` then ``valid = slot[None, :] < c``) must wait too,
    or it takes the shape of its other operands alone and a later walk never corrects it."""
    if not waiting:
        return waiting
    closed = set(waiting)
    assigns = [
        (stmt.targets[0].id, stmt.value)
        for stmt in walk_nodes(tree)
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
    ]
    grew = True
    while grew:
        grew = False
        for name, value in assigns:
            if name not in closed and reads_any(value, closed):
                closed.add(name)
                grew = True
    return frozenset(closed)


def harvest_walk(
    tree: ast.AST,
    shape_table: dict[str, tuple[str, ...]],
    dtype_table: dict[str, str] | None,
    scalar_helpers: set[str] | None,
    waiting: frozenset[str],
) -> None:
    """One walk of :func:`harvest_local_shapes`: every assignment except one reading a ``waiting`` alias, then the
    aliases."""
    # A name bound both as alias (``padded = x``) and allocation (``padded = np.zeros(...)``)
    # takes the ALLOCATION's shape; defer aliases so only unclaimed targets get them
    # (ast.walk is not source order).
    aliases: list[tuple[str, str]] = []
    waiting = waiting_closure(tree, waiting)
    for stmt in walk_nodes(tree):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        if numpy_submodule_attr(stmt.value, "linalg") in ("eigh", "eigvalsh"):
            harvest_eigh(target, stmt.value, shape_table)
            continue
        if not isinstance(target, ast.Name):
            continue
        rhs = optional_constructor(stmt.value)
        if isinstance(rhs, ast.Name):
            # Name = Name alias -- inherit shape and dtype from the source, after every allocation.
            aliases.append((target.id, rhs.id))
            continue
        if waiting and reads_any(rhs, waiting):
            continue
        harvest_assign(target.id, rhs, shape_table, dtype_table, scalar_helpers)
    for name, src in aliases:
        src_shape = shape_table.get(src)
        if src_shape and name not in shape_table:
            shape_table[name] = tuple(src_shape)
        if dtype_table is not None:
            src_dt = dtype_table.get(src)
            if src_dt is not None and name not in dtype_table:
                dtype_table[name] = src_dt


def harvest_eigh(target: ast.expr, call: ast.expr, shape_table: dict[str, tuple[str, ...]]) -> None:
    """``w, U = np.linalg.eigh(A)`` / ``w = np.linalg.eigvalsh(A)`` kept as a call: ``w`` is ``(n,)`` and ``U`` is
    ``(n, n)`` for the square ``(n, n)`` operand."""
    if not isinstance(call, ast.Call) or not call.args:
        return
    ext = iter_extent_of(call.args[0], shape_table)
    if ext is not None and len(ext) == 2:
        n = ast.unparse(ext[0])
    elif isinstance(call.args[0], ast.Name):
        n = f"{call.args[0].id}.shape[0]"
    else:
        return
    names = [e.id for e in target.elts if isinstance(e, ast.Name)] if isinstance(target, ast.Tuple) else []
    if isinstance(target, ast.Name):
        names = [target.id]
    shapes = [(n,), (n, n)]
    for name, shape in zip(names, shapes, strict=False):
        shape_table.setdefault(name, shape)


def optional_constructor(rhs: ast.expr) -> ast.expr:
    """``X = np.zeros(.., dtype=..) if cond else None`` read as its constructor so the local is typed and sized (untyped complex would default real)."""
    if isinstance(rhs, ast.IfExp):
        ctor = [b for b in (rhs.body, rhs.orelse) if isinstance(b, ast.Call)]
        none_br = [b for b in (rhs.body, rhs.orelse) if isinstance(b, ast.Constant) and b.value is None]
        if len(ctor) == 1 and len(none_br) == 1:
            return ctor[0]
    return rhs


def harvest_assign(
    target_id: str,
    rhs: ast.expr,
    shape_table: dict[str, tuple[str, ...]],
    dtype_table: dict[str, str] | None,
    scalar_helpers: set[str] | None,
) -> None:
    """Seed the shape (and dtype) of ``target_id = rhs``."""
    # ``nxt = data[partner]`` -- a gather or a slice of an array carries the BASE's dtype, not the
    # sweep's float default (an int64 value round-tripped through a float temp).
    if (
        isinstance(rhs, ast.Subscript)
        and isinstance(rhs.value, ast.Name)
        and dtype_table is not None
        and target_id not in dtype_table
    ):
        src_dtype = dtype_table.get(rhs.value.id)
        if src_dtype is not None:
            dtype_table[target_id] = src_dtype
    # ``np.linalg.<op>`` is a TWO-level attribute the single-level ``np.<attr>`` gate below never
    # matches: register what the solve / inv / cholesky expanders write -- ``solve`` returns x with
    # b's shape (not the square A's); ``inv`` / ``cholesky`` are shape-preserving.
    linalg_op = numpy_submodule_attr(rhs, "linalg")
    if linalg_op in ("solve", "inv", "cholesky") and isinstance(rhs, ast.Call):
        source_arg = rhs.args[1] if linalg_op == "solve" and len(rhs.args) >= 2 else (rhs.args[0] if rhs.args else None)
        if isinstance(source_arg, ast.Name):
            linalg_source_shape = shape_table.get(source_arg.id)
            if linalg_source_shape:
                shape_table[target_id] = tuple(linalg_source_shape)
        return
    if isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Attribute) and is_numpy_module(rhs.func.value):
        harvest_np_call(target_id, rhs, rhs.func.attr, shape_table, dtype_table)
        return
    if is_scalar_helper_call(rhs, scalar_helpers):
        return
    # Last-ditch shape mirroring for BinOp/UnaryOp/Compare/BoolOp/Subscript/Call expressions
    # from operand shapes (broadcast/slice/gather); an all-size-1 broadcast is a scalar.
    if (
        isinstance(rhs, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.Subscript, ast.Call))
        and target_id not in shape_table
    ):
        ext = iter_extent_of(rhs, shape_table)
        if ext is not None and not extent_is_scalar(ext):
            shape_table[target_id] = tuple(ast.unparse(e) for e in ext)


def harvest_np_call(
    target_id: str,
    rhs: ast.Call,
    attr: str,
    shape_table: dict[str, tuple[str, ...]],
    dtype_table: dict[str, str] | None,
) -> None:
    """``target = np.<attr>(...)``: its dtype from a ``dtype=`` hint, and the output shape the call
    determines from its args."""
    if dtype_table is not None:
        dt = dtype_from_constructor(rhs)
        if dt is not None:
            dtype_table[target_id] = dt
    if attr in NP_ZEROS_ALIASES:
        harvest_zeros_like(target_id, rhs, attr, shape_table)
    elif (counted := counted_constructor_shape(attr, rhs.args)) is not UNHANDLED:
        if counted is not None:
            shape_table[target_id] = counted
    elif attr in NP_ELEMENTWISE and rhs.args:
        # Elementwise broadcast ops: the broadcast of the args' extents.
        ext = broadcast_children(rhs.args, shape_table)
        if ext is not None:
            shape_table[target_id] = tuple(ast.unparse(e) for e in ext)
    elif (
        attr in {"copy", "asarray", "ascontiguousarray", "triu", "flip"}
        and rhs.args
        and isinstance(rhs.args[0], ast.Name)
    ):
        src_shape = shape_table.get(rhs.args[0].id)
        if src_shape:
            shape_table[target_id] = tuple(src_shape)
    elif attr == "transpose" and rhs.args and isinstance(rhs.args[0], ast.Name):
        harvest_transpose(target_id, rhs.args[0], rhs, shape_table)
    elif target_id not in shape_table:
        # Any other ``np.<func>(...)`` whose result shape ``iter_extent_of`` derives: axis-aware
        # reductions (``rsq = np.sum(dpos * dpos, axis=2)``) and elementwise math wrapping one.
        ext = iter_extent_of(rhs, shape_table)
        if ext is not None:
            shape_table[target_id] = tuple(ast.unparse(e) for e in ext)


#: What :func:`counted_constructor_shape` returns for a call it does not size.
UNHANDLED = NotImplemented


def counted_constructor_shape(attr: str, args: Sequence[ast.expr]) -> tuple[str, ...] | NotImplementedType | None:
    """Shape from count args: eye(M[,N]) -> (M, M|N), linspace(...,n) -> (n,), arange(stop) -> (stop,),
    identity(n) -> (n, n); :data:`UNHANDLED` otherwise.
    """
    if attr == "eye" and args:
        first_tok = ast.unparse(args[0])
        return (first_tok, ast.unparse(args[1]) if len(args) >= 2 else first_tok)
    if attr == "linspace" and len(args) >= 3:
        return (ast.unparse(args[2]),)
    if attr == "arange" and args:
        return (ast.unparse(args[0]),) if len(args) == 1 else None
    if attr == "identity" and args:
        tok = ast.unparse(args[0])
        return (tok, tok)
    return UNHANDLED


def harvest_zeros_like(target_id: str, rhs: ast.Call, attr: str, shape_table: dict[str, tuple[str, ...]]) -> None:
    """``np.zeros_like(other)`` -> other's shape; ``np.zeros((N,M))``/``np.ndarray(shape=...)`` from positional/shape kw (tuple, Name, int, ``x.shape`` or resolved ``arr.shape[i]`` arithmetic)."""
    if attr.endswith("_like") and rhs.args and isinstance(rhs.args[0], ast.Name):
        src_shape = shape_table.get(rhs.args[0].id)
        if src_shape:
            shape_table[target_id] = tuple(src_shape)
        return
    shape_arg = ctor_shape_arg(rhs)
    if shape_arg is None:
        return
    if isinstance(shape_arg, (ast.Tuple, ast.List)):
        shape_table[target_id] = tuple(resolve_shape_token(e, shape_table) for e in shape_arg.elts)
    elif isinstance(shape_arg, ast.Name):
        shape_table[target_id] = (shape_arg.id,)
    elif isinstance(shape_arg, ast.Constant) and isinstance(shape_arg.value, int):
        shape_table[target_id] = (str(shape_arg.value),)
    elif isinstance(shape_arg, ast.Attribute) and shape_arg.attr == "shape":
        if isinstance(shape_arg.value, ast.Name):
            src = shape_table.get(shape_arg.value.id)
            if src is not None:
                shape_table[target_id] = tuple(src)
    elif isinstance(shape_arg, (ast.Subscript, ast.BinOp)):
        shape_table[target_id] = (resolve_shape_token(shape_arg, shape_table),)


def harvest_transpose(target_id: str, source: ast.Name, rhs: ast.Call, shape_table: dict[str, tuple[str, ...]]) -> None:
    """``np.transpose(A[, axes])``: A's shape permuted, or reversed without an axes tuple."""
    src_shape = shape_table.get(source.id)
    if not src_shape:
        return
    if len(rhs.args) >= 2 and isinstance(rhs.args[1], ast.Tuple):
        perm = [e.value for e in rhs.args[1].elts if isinstance(e, ast.Constant) and isinstance(e.value, int)]
        if len(perm) == len(src_shape):
            shape_table[target_id] = tuple(src_shape[p] for p in perm)
    else:
        shape_table[target_id] = tuple(reversed(src_shape))


def collect_dim_aliases(tree: ast.FunctionDef, array_names: set[str]) -> dict[str, str]:
    """Map each dimension local to its definition, for :func:`lib_nodes.dims_agree`.

    Dimension locals spelled off a parameter's shape (``batch = batch_size``) must be
    recognised as aliases of the same extent. Unlike ``collect_inlined_scalar_defs``, keep a
    name only when neither it nor any identifier it reads is a known array (a BinOp over
    arrays is not a dimension). A ``.shape[i]`` read is masked out before the array test and
    resolved later by :func:`lib_nodes.substitute_dim_aliases`.
    """
    candidates = collect_inlined_scalar_defs(tree, None)
    return {
        name: rhs
        for name, rhs in candidates.items()
        if name not in array_names and not (array_names & set(DIM_IDENT_RE.findall(SHAPE_READ_RE.sub("", rhs))))
    }
