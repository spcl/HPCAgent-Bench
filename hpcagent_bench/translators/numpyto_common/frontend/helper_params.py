# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Kept helpers: parameter descriptors inferred from call-site arguments."""

import ast
import contextlib
import dataclasses
import types
from collections.abc import Sequence

from hpcagent_bench.translators.numpyto_common import dtypes
from hpcagent_bench.translators.numpyto_common.ast_build import walk_nodes
from hpcagent_bench.translators.numpyto_common.frontend.initialize import call_name
from hpcagent_bench.translators.numpyto_common.frontend.inlining import collect_assigned_names
from hpcagent_bench.translators.numpyto_common.frontend.shapes import (
    assigns_to,
    bindings,
    indexed_assignments,
    resolve_array_ref,
    store_count,
)
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc, ScalarDesc, SymbolDesc, descs
from hpcagent_bench.translators.numpyto_common.lib_nodes.dims import DIM_IDENT_RE
from hpcagent_bench.translators.numpyto_common.subscripts import is_full_slice, slices_array_argument

__all__ = [
    "MAX_ARG_DEPTH",
    "ConstArg",
    "DescEntry",
    "DescKey",
    "boolean_valued_argument",
    "call_site_renames",
    "constant_param",
    "infer_helper_params",
    "infer_param_desc",
    "integer_valued_argument",
    "is_temporary",
    "keeps_parameter_dtype",
    "mark_written_outputs",
    "name_param",
    "reject_subscripted_scalar_params",
    "rename_dims",
    "rename_shadowing_bindings",
    "resolved_array_param",
    "subscript_param",
    "widen_counting_scalar_params",
]

#: How deep the argument classifiers recurse before answering no.
MAX_ARG_DEPTH = 8


#: Value of an ``ast.Constant``, spelled as the ast module itself types it. A call site in the
#: corpus passes int, float, str, bool or None; the rest of the union is what ast admits.
ConstArg = int | float | complex | str | bytes | bool | None | types.EllipsisType


#: One entry of a scope's descriptor table -- what a helper's arguments resolve against.
DescEntry = ArrayDesc | ScalarDesc | SymbolDesc


#: A descriptor table's value fingerprint (see :func:`desc_key`).
DescKey = tuple[tuple[str, str], ...]


def resolved_array_param(
    fn: ast.FunctionDef | None, arg: ast.expr, pname: str, arr_by: dict[str, ArrayDesc]
) -> DescEntry | None:
    """The array descriptor of helper parameter ``pname`` when ``arg`` resolves to an array, else None."""
    res = resolve_array_ref(fn, arg, arr_by) if fn is not None else None
    if res is None:
        return None
    shape, dtype = res
    return ArrayDesc(name=pname, dtype=dtype, shape=shape, is_output=False)


def name_param(
    arg: ast.Name,
    pname: str,
    arr_by: dict[str, ArrayDesc],
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    fn: ast.FunctionDef | None,
) -> DescEntry | None:
    """The descriptor of helper parameter ``pname`` bound to the name ``arg``."""
    if arg.id in arr_by:
        a = arr_by[arg.id]
        return ArrayDesc(name=pname, dtype=a.dtype, shape=a.shape, is_output=False, is_index=a.is_index)
    if arg.id in sca_by:
        return ScalarDesc(name=pname, dtype=sca_by[arg.id].dtype)
    if arg.id in sym_by:
        return SymbolDesc(name=pname)
    return resolved_array_param(fn, arg, pname, arr_by)


def subscript_param(
    arg: ast.Subscript, base: str, pname: str, arr_by: dict[str, ArrayDesc], fn: ast.FunctionDef | None
) -> DescEntry | None:
    """The descriptor of helper parameter ``pname`` bound to a subscript of ``base``."""
    resolved = resolved_array_param(fn, arg, pname, arr_by)
    if resolved is not None:
        return resolved
    if base in arr_by:
        # Every axis indexed: a scalar element of the array.
        return ScalarDesc(name=pname, dtype=arr_by[base].dtype)
    return None


def constant_param(arg: ast.Constant, pname: str) -> DescEntry:
    """The scalar descriptor of helper parameter ``pname`` bound to a literal."""
    if isinstance(arg.value, bool):
        return ScalarDesc(name=pname, dtype="bool")
    if isinstance(arg.value, int):
        return ScalarDesc(name=pname, dtype="int")
    return ScalarDesc(name=pname, dtype="float64")


def infer_param_desc(
    arg: ast.expr,
    pname: str,
    arr_by: dict[str, ArrayDesc],
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    fn: ast.FunctionDef | None = None,
) -> DescEntry:
    """A helper parameter's descriptor, read off the call-site argument; its class says what kind it is."""
    found: DescEntry | None = None
    if isinstance(arg, ast.Name):
        found = name_param(arg, pname, arr_by, sca_by, sym_by, fn)
    elif isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name):
        found = subscript_param(arg, arg.value.id, pname, arr_by, fn)
    elif isinstance(arg, ast.Constant):
        return constant_param(arg, pname)
    if found is not None:
        return found
    # An array-valued expression argument (``relu(x @ w2 + b2)``).
    found = resolved_array_param(fn, arg, pname, arr_by)
    if found is not None:
        return found
    if boolean_valued_argument(arg, fn, sca_by):
        return ScalarDesc(name=pname, dtype="bool")
    if integer_valued_argument(arg, fn, sca_by, sym_by):
        return ScalarDesc(name=pname, dtype="int")
    return ScalarDesc(name=pname, dtype="float64")


def once_bound_value(fn: ast.FunctionDef, name: str) -> ast.expr | None:
    """The value of the one assignment naming ``name`` as a target anywhere in ``fn``, else ``None``.

    The name has to be bound nowhere else, in ANY form: an augmented assignment (``acc += x``), an unpacked
    target, a loop target or a walrus gives it a second value, so reading its first one alone would type an
    accumulator started at ``0`` as an integer."""
    stores = store_count(fn, name)
    bound = [s.value for s in assigns_to(fn, name)]
    return bound[0] if len(bound) == 1 and stores == 1 else None


def boolean_valued_argument(
    arg: ast.expr, fn: ast.FunctionDef | None, sca_by: dict[str, ScalarDesc], depth: int = 0
) -> bool:
    """Whether ``arg`` is a PREDICATE -- a comparison, an and/or/not, or a local bound to one.

    Without this such an argument falls to the float64 default and the helper declares a real dummy
    for a flag its own body branches on. In C that compiles (any nonzero double is true) and only
    reads wrong; Fortran says so outright -- gromacs_nbnxm's ``_inner_4x4`` took
    ``(ci_flags[e] & 2) != 0`` into ``real(c_double) :: do_coul``, then ``if (do_coul) then``:
    "IF clause requires a scalar LOGICAL expression", and the call itself "passed LOGICAL(4) to
    REAL(8)".

    Checked BEFORE :func:`integer_valued_argument` so a predicate is never read as an int: numpy
    lets a bool do arithmetic, but the dummy's DECLARED kind is what the branch is compiled against.
    Deliberately narrow -- only what is a predicate by construction, never a value that merely
    happens to be 0 or 1.
    """
    if depth > MAX_ARG_DEPTH:
        return False
    if isinstance(arg, ast.Constant):
        return isinstance(arg.value, bool)
    if isinstance(arg, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.Not):
        return True
    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "bool":
        return True
    if isinstance(arg, ast.Name):
        scalar = sca_by.get(arg.id)
        if scalar is not None:
            return str(scalar.dtype) == "bool"
        if fn is None:
            return False
        # A local every binding of which is a predicate (``b_top = True`` then ``b_top = top`` with ``top = branch == 0``):
        # a flag, whichever binding reaches the call. Any other binding form (``+=``, a loop target, an unpack) decides
        # nothing here.
        values = all_bound_values(fn, arg.id)
        return bool(values) and all(boolean_valued_argument(v, fn, sca_by, depth + 1) for v in values)
    return False


def all_bound_values(fn: ast.FunctionDef, name: str) -> list[ast.expr]:
    """Every value ``name`` is assigned in ``fn`` by plain ``name = <value>``, or ``[]`` when it is also bound any other way
    (an augmented assignment, an unpacked or loop target, a walrus)."""
    values: list[ast.expr] = []
    for node in assigns_to(fn, name):
        if len(node.targets) != 1:
            return []
        values.append(node.value)
    return values if store_count(fn, name) == len(values) else []


def integer_valued_argument(
    arg: ast.expr, fn: ast.FunctionDef | None, sca_by: dict[str, ScalarDesc], sym_by: dict[str, SymbolDesc]
) -> bool:
    """Whether ``arg`` is integer arithmetic over shape symbols, int scalars and int literals (:class:`ScalarTyper`).

    An EXTENT passed into a shape-generic helper is exactly this shape -- ``4 * cells_per_dim *
    cells_per_dim * cells_per_dim``, or a local bound to one. Without this it falls to the float64
    default below, and the helper declares ``const double max_neighs`` while its body subscripts
    with it: "array subscript is not an integer" in C, ``bool*[double]`` in C++, "Legacy Extension:
    REAL array index" in Fortran. True division is excluded, since it is a float in numpy too."""
    return ScalarTyper(fn, sca_by, sym_by, {}).integer(arg, fn)


def infer_helper_params(
    pnames: list[str],
    args: Sequence[ast.expr],
    arr_by: dict[str, ArrayDesc],
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    fn: ast.FunctionDef | None = None,
) -> tuple[list[ArrayDesc], list[ScalarDesc], list[SymbolDesc]]:
    """Split a helper's (param, call-arg) pairs into array / scalar / symbol
    descriptors inferred from each call-site argument.

    An array argument that is not one of the calling function's own parameters is a TEMPORARY the
    caller allocates (:func:`is_temporary`), and temporaries live in the compute dtype
    (a bf16 / fp8 local is emitted as float): the helper's parameter takes that dtype, so the pointer
    types agree."""
    formal = {a.arg for a in fn.args.args} if fn is not None else None
    arrays: list[ArrayDesc] = []
    scalars: list[ScalarDesc] = []
    symbols: list[SymbolDesc] = []
    # Inference reads the caller's assignments once per argument and rewrites nothing.
    with contextlib.nullcontext() if fn is None else indexed_assignments(fn):
        for pname, arg in zip(pnames, args, strict=False):
            desc = infer_param_desc(arg, pname, arr_by, sca_by, sym_by, fn)
            if isinstance(desc, ArrayDesc):
                if is_temporary(arg, formal, fn) and desc.dtype:
                    desc = dataclasses.replace(desc, dtype=dtypes.compute_dtype(desc.dtype))
                arrays.append(desc)
            elif isinstance(desc, SymbolDesc):
                symbols.append(desc)
            else:
                scalars.append(desc)
    renamed = call_site_renames(pnames, args, {d.name for d in descs(scalars, symbols)})
    arrays = [dataclasses.replace(a, shape=tuple(rename_dims(dim, renamed) for dim in a.shape)) for a in arrays]
    return arrays, scalars, symbols


def call_site_renames(pnames: list[str], args: Sequence[ast.expr], params: set[str]) -> dict[str, str]:
    """Caller name -> the helper's scalar or symbol parameter bound to it at this call site (``c_in``
    for ``in_channels``). An array argument's shape arrives in the CALLER's vocabulary, so a helper
    computing ``c_in // groups`` could not prove it equal to its weight's ``in_channels //
    conv2d_groups``; renamed, both sides speak the helper's."""
    renamed: dict[str, str] = {}
    for pname, arg in zip(pnames, args, strict=False):
        if pname in params and isinstance(arg, ast.Name) and arg.id != pname:
            renamed.setdefault(arg.id, pname)
    return renamed


def rename_shadowing_bindings(
    hfn: ast.FunctionDef,
    args: Sequence[ast.expr],
    owner_fn: ast.FunctionDef,
    arr_by: dict[str, ArrayDesc],
    held: set[str] | None = None,
) -> None:
    """Rename each parameter or local of ``hfn`` that shares a name with one of its CALLER's names.

    Extents cross the call in both directions spelled in names: an array argument's arrive in the
    caller's vocabulary (:func:`call_site_renames` translates only the names the call passes, the free ones
    are threaded in as extra symbols under the same names), and the return buffer's are respelled for
    the caller, keeping every name the caller holds. A helper binding one of those names reads its
    own value in place of the caller's, or hands its own to the caller.
    conv2d_sub_tanh_sub_avgpool's ``_avgpool2d(x4, kernel_size_pool, ...)`` sized ``x4`` -- spelled
    in the conv's ``kernel_size`` -- by the pool's ``kernel_size`` parameter, and
    convt3d_bn_avgpool_avgpool's pooled ``od`` sized the caller's buffer by the caller's unpooled
    ``od``. The helper's binding is the one renamed: its names are private, the caller's are the
    ABI. A parameter the call binds to the caller name it shares means the same thing on both sides.

    Only names an extent can be spelled in count: an array is never one, so neither the caller's
    arrays nor the helper's array parameters are renamed. ``held``, when the caller passes it, is the
    set of names the call site holds (the extent chase has it), so no caller name is re-resolved.
    """
    # The caller is read here and only ``hfn`` is rewritten below.
    with indexed_assignments(owner_fn):
        arg_shapes = [resolve_array_ref(owner_fn, arg, arr_by) for arg in args]
        if held is None:
            caller = {a.arg for a in owner_fn.args.args} | set(collect_assigned_names(owner_fn.body))
            caller = {n for n in caller if resolve_array_ref(owner_fn, ast.Name(id=n, ctx=ast.Load()), arr_by) is None}
        else:
            caller = held - set(arr_by)
    for resolved in arg_shapes:
        if resolved is not None:
            caller.update(ident for dim in resolved[0] for ident in DIM_IDENT_RE.findall(str(dim)))
    keep = {
        a.arg
        for a, v, resolved in zip(hfn.args.args, args, arg_shapes, strict=False)
        if resolved is not None or (isinstance(v, ast.Name) and v.id == a.arg)
    }
    own = {a.arg for a in hfn.args.args} | set(collect_assigned_names(hfn.body))
    clash = sorted((caller & own) - keep)
    if not clash:
        return
    taken = own | caller | {n.id for n in walk_nodes(hfn) if isinstance(n, ast.Name)}
    fresh: dict[str, str] = {}
    for name in clash:
        k = 1
        while f"{name}_{k}" in taken:
            k += 1
        fresh[name] = f"{name}_{k}"
        taken.add(fresh[name])
    for a in hfn.args.args:
        a.arg = fresh.get(a.arg, a.arg)
    for node in walk_nodes(hfn):
        if isinstance(node, ast.Name) and node.id in fresh:
            node.id = fresh[node.id]


def rename_dims(dim: str, renamed: dict[str, str]) -> str:
    """``dim`` with every identifier ``renamed`` maps replaced (a shape token is an expression)."""
    if not renamed:
        return dim
    return DIM_IDENT_RE.sub(lambda m: renamed.get(m.group(0), m.group(0)), str(dim))


def is_temporary(arg: ast.expr, formal: set[str] | None, fn: ast.FunctionDef | None = None) -> bool:
    """Whether a call argument is a buffer the caller allocates -- a local, or an expression the call site
    materialises into one (``relu(input @ w1 + b1)``, a bounded window ``w[a:b]``:
    :func:`~hpcagent_bench.translators.numpyto_common.frontend.callsite.build_callsite_stmts`) --
    rather than one of the caller's own parameters or an index into one, passed through in its storage dtype."""
    if formal is None:
        return False
    # An index chain (``w[0]``, ``w[0][1]``) of a parameter is a pointer offset into it, in its storage dtype: only a
    # bounded window is copied into a buffer of the caller's own (:func:`slices_array_argument`).
    base = arg
    while isinstance(base, ast.Subscript) and not slices_array_argument(base) and constant_index(base.slice):
        base = base.value
    if not isinstance(base, ast.Name):
        return True
    return not (base.id in formal or (fn is not None and keeps_parameter_dtype(fn, base.id, formal)))


def constant_index(index: ast.expr) -> bool:
    """Whether ``index`` is made of integer literals and whole-axis colons: a fixed offset into the buffer, which
    every backend passes as a pointer (a variable index is copied into a buffer of the caller's own)."""
    elts = index.elts if isinstance(index, ast.Tuple) else [index]
    return all(
        (isinstance(e, ast.Constant) and isinstance(e.value, int)) or (isinstance(e, ast.Slice) and is_full_slice(e))
        for e in elts
    )


def keeps_parameter_dtype(fn: ast.FunctionDef, name: str, formal: set[str], depth: int = 3) -> bool:
    """Whether every binding of the local ``name`` copies a parameter's buffer and so keeps its element dtype:
    ``hn = h0.copy()``, ``np.copy(h0)``, ``layer_in = np.empty_like(out)`` (no ``dtype=``), a slice of a parameter,
    or a local that is itself one. The emitter declares such a local in the parameter's storage dtype, so a helper
    parameter it fills takes that dtype too and not the compute dtype of a fresh temporary."""
    bindings = assigns_to(fn, name)
    return depth > 0 and bool(bindings) and all(copies_parameter(fn, b.value, formal, depth) for b in bindings)


COPY_LIKE = frozenset({"copy", "empty_like", "zeros_like", "ones_like"})


def copies_parameter(fn: ast.FunctionDef, value: ast.expr, formal: set[str], depth: int) -> bool:
    """Whether ``value`` is a parameter's buffer, a copy of one, or a same-shaped fresh one (:func:`keeps_parameter_dtype`)."""
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr in COPY_LIKE:
        if any(k.arg == "dtype" for k in value.keywords):
            return False
        source = value.args[0] if value.args else value.func.value
        return copies_parameter(fn, source, formal, depth)
    base = value
    while isinstance(base, ast.Subscript):
        base = base.value
    if not isinstance(base, ast.Name):
        return False
    return base.id in formal or keeps_parameter_dtype(fn, base.id, formal, depth - 1)


def reject_subscripted_scalar_params(hfn: ast.FunctionDef, scalars: list[ScalarDesc], name: str) -> None:
    """Refuse a helper whose SCALAR parameter is indexed in its own body.

    A parameter's kind is inferred from the call-site argument, and an argument that resolves to
    nothing at all falls through to "scalar, float64" -- which is what happens to a caller local
    bound from another helper's call (channel_flow's ``b = build_up_b(...)``, whose shape does not
    exist until that call is lowered). The helper body then indexes a by-value double: C passes a
    pointer into a double slot, and gfortran rejects the subroutine outright ("VALUE attribute
    conflicts with FUNCTION attribute"). The body's own use is the evidence the inference was
    wrong, so say so here rather than emit against it.
    """
    # A parameter the body rebinds (``kernel_size = _as_tuple(kernel_size, 2)``, ``stride = kernel_size``) is indexed as
    # what it was rebound to, a tuple a later splice of the callee folds; only a parameter indexed as the scalar the call
    # site passed is the contradiction.
    rebound = {t.id for n in walk_nodes(hfn) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    by_name = {s.name for s in scalars} - rebound
    indexed = sorted(
        {
            n.value.id
            for n in walk_nodes(hfn)
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in by_name
        }
    )
    if indexed:
        raise NotImplementedError(
            f"helper {name!r} indexes {indexed}, which the call site typed as scalars; "
            f"the argument's shape is not resolvable where the helper is built"
        )


def widen_counting_scalar_params(hfn: ast.FunctionDef, scalars: list[ScalarDesc]) -> None:
    """Re-type, in place, every float SCALAR parameter ``hfn`` counts or indexes with.

    A parameter's dtype is inferred from the CALL-SITE argument, and an argument the resolver
    cannot type falls through to ``float64`` -- which is what an element of a kernel LOCAL array
    does (spgemm_hash passes ``row_bin[row]``, an ``int64`` local), and what a local bound from
    another helper's call does (``ts = _table_size(...)``). Inlined, that cost nothing: the body was
    spliced into the caller and the value kept its own type. As a kept helper it is a declared
    ``double``, and the body then counts and subscripts with it -- ``invalid types 'int64_t*
    [double]' for array subscript`` out of g++, and the same complaint from C and gfortran.

    The body's own use is the evidence: ``range()`` counts, and a subscript indexes, and neither
    takes a float in any of the three languages. :func:`reject_subscripted_scalar_params` reads the
    same evidence for the case where the kind, not the width, is wrong.
    """
    floats = {s.name for s in scalars if not str(s.dtype).startswith(("int", "uint", "bool"))}
    if not floats:
        return
    counted: set[str] = set()
    for node in walk_nodes(hfn):
        positions: list[ast.expr] = []
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
            positions.extend(node.args)
        elif isinstance(node, ast.Subscript):
            positions.append(node.slice)
        for position in positions:
            counted |= {n.id for n in walk_nodes(position) if isinstance(n, ast.Name) and n.id in floats}
    for index, desc in enumerate(scalars):
        if desc.name in counted:
            scalars[index] = dataclasses.replace(desc, dtype="int64")


def mark_written_outputs(hfn: ast.FunctionDef, arrays: list[ArrayDesc]) -> None:
    """Mark every array param the helper WRITES to (``p[i] = ...``) as an output
    (drops ``const`` on the pointer), a scatter ``np.<ufunc>.at(p, ...)`` included."""
    written: set[str] = set()
    for n in walk_nodes(hfn):
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AugAssign) else []
        for t in targets:
            if isinstance(t, ast.Name):
                written.add(t.id)
            elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                written.add(t.value.id)
        # An unbuffered scatter writes its first argument: ``np.add.at(fx, nodelist, sfx)`` (lulesh's ``_integrate_stress``).
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "at"
            and n.args
            and isinstance(n.args[0], ast.Name)
        ):
            written.add(n.args[0].id)
    for a in arrays:
        if a.name in written:
            a.is_output = True


def tuple_returns(hfn: ast.FunctionDef) -> list[ast.Tuple]:
    """Every returned tuple of ``hfn``, in source order."""
    return [n.value for n in walk_nodes(hfn) if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple)]


#: Math functions whose result is a real number whatever their arguments.
REAL_FUNCTIONS = frozenset(
    {"sqrt", "exp", "expm1", "log", "log1p", "log2", "log10", "sin", "cos", "tan", "arcsin", "arccos", "arctan",
     "asin", "acos", "atan", "arctan2", "atan2", "sinh", "cosh", "tanh", "erf", "float", "fabs", "hypot", "mean",
     "std", "var", "float64", "float32"}
)  # fmt: skip
#: Functions whose result has the type of the arguments they select among or combine (integer when all are).
SELECTING_FUNCTIONS = frozenset(
    {"min", "max", "abs", "minimum", "maximum", "sum", "clip", "square", "power", "pow"}
)  # fmt: skip
#: Operators whose result is an integer when both operands are.
INTEGER_OPS = (
    ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.Pow, ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr,
    ast.BitXor,
)  # fmt: skip
#: Casts whose result is an integer.
INTEGER_CASTS = frozenset({"int", "len", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"})


@dataclasses.dataclass(slots=True)
class ScalarTyper:
    """Decides whether a scalar expression of a function is integer or real, from every way its names are bound: the
    one classifier of a scalar's kind for a helper's parameters, its tuple elements and its result.

    ``fn`` is the function being typed, whose parameters are typed by ``scalars`` and ``symbols``; the other helpers
    (``helpers``) reached through a call or an unpacked tuple have parameters of unknown type, so a name that
    is one of those is neither integer nor real. Without ``fn`` (a call site read on its own) a local cannot be
    chased and is neither."""

    fn: ast.FunctionDef | None
    scalars: dict[str, ScalarDesc]
    symbols: dict[str, SymbolDesc]
    helpers: dict[str, ast.FunctionDef]

    def maps(self, owner: ast.FunctionDef | None) -> tuple[dict[str, ScalarDesc], dict[str, SymbolDesc]]:
        """The parameter types known inside ``owner``: the typed helper's own, nothing for any other."""
        return (self.scalars, self.symbols) if owner is self.fn else ({}, {})

    def bindings(self, name: str, owner: ast.FunctionDef) -> tuple[list[tuple[ast.expr, ast.FunctionDef]], bool]:
        """Every expression ``name`` takes its value from in ``owner``, each with the function it reads names in, and
        whether those are ALL the bindings (a loop over an array, a walrus or a ``with`` binds it too).

        An augmented assignment binds ``name <op> value``, a ``range`` loop target an integer, and a name unpacked from
        a tuple-returning helper the matching element of that helper's returns."""
        bound: list[tuple[ast.expr, ast.FunctionDef]] = []
        for n in bindings(owner, name):
            if isinstance(n, ast.AugAssign):
                bound.append((ast.BinOp(left=n.target, op=n.op, right=n.value), owner))
            elif isinstance(n, ast.For):
                if (
                    isinstance(n.target, ast.Name)
                    and isinstance(n.iter, ast.Call)
                    and isinstance(n.iter.func, ast.Name)
                    and n.iter.func.id == "range"
                ):
                    bound.append((ast.Constant(value=0), owner))
            else:
                bound.extend(self.assigned(name, n, owner))
        return bound, store_count(owner, name) == len(bound)

    def assigned(self, name: str, node: ast.Assign, owner: ast.FunctionDef) -> list[tuple[ast.expr, ast.FunctionDef]]:
        """The values one assignment gives ``name``: its own, an element of a tuple value, or of a helper's returns."""
        found: list[tuple[ast.expr, ast.FunctionDef]] = []
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == name:
                found.append((node.value, owner))
            elif isinstance(target, ast.Tuple):
                k = next((i for i, t in enumerate(target.elts) if isinstance(t, ast.Name) and t.id == name), None)
                if k is None:
                    continue
                value = node.value
                if isinstance(value, ast.Tuple) and len(value.elts) == len(target.elts):
                    found.append((value.elts[k], owner))
                elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in self.helpers:
                    callee = self.helpers[value.func.id]
                    found.extend((r.elts[k], callee) for r in tuple_returns(callee) if k < len(r.elts))
        return found

    def callee_returns(self, call: ast.Call) -> list[tuple[ast.expr, ast.FunctionDef]]:
        """The return expressions of the kept helper ``call`` calls, each with the helper it reads names in."""
        callee = self.helpers.get(call.func.id) if isinstance(call.func, ast.Name) else None
        if callee is None:
            return []
        return [(n.value, callee) for n in walk_nodes(callee) if isinstance(n, ast.Return) and n.value is not None]

    def integer(
        self, value: ast.expr, owner: ast.FunctionDef | None, seen: frozenset[tuple[str, str]] = frozenset()
    ) -> bool:
        """Whether ``value`` is integer arithmetic, or a name ALL of whose bindings are (``n = 0`` and ``n += 1``)."""
        if isinstance(value, ast.Constant):
            return isinstance(value.value, int) and not isinstance(value.value, bool)
        if isinstance(value, ast.BinOp):
            # ``2 ** -1`` is a float: a power is an integer only for a non-negative literal exponent.
            power = isinstance(value.op, ast.Pow)
            exponent = value.right.value if power and isinstance(value.right, ast.Constant) else None
            return (
                isinstance(value.op, INTEGER_OPS)
                and (not power or (isinstance(exponent, int) and not isinstance(exponent, bool) and exponent >= 0))
                and all(self.integer(v, owner, seen) for v in (value.left, value.right))
            )
        if isinstance(value, ast.UnaryOp):
            return isinstance(value.op, (ast.UAdd, ast.USub, ast.Invert)) and self.integer(value.operand, owner, seen)
        if isinstance(value, ast.IfExp):
            return self.integer(value.body, owner, seen) and self.integer(value.orelse, owner, seen)
        if isinstance(value, ast.Call):
            name = call_name(value)
            if name in INTEGER_CASTS:
                return True
            if name in SELECTING_FUNCTIONS and name != "sum":
                return bool(value.args) and all(self.integer(a, owner, seen) for a in value.args)
            returns = self.callee_returns(value)
            mark = ("call", call_name(value) or "")
            if not returns or mark in seen:
                return bool(returns)
            return all(self.integer(e, h, seen | {mark}) for e, h in returns)
        if isinstance(value, ast.Name):
            scalars, symbols = self.maps(owner)
            declared = value.id in symbols or (value.id in scalars and dtypes.is_integer(scalars[value.id].dtype))
            if value.id in scalars and not declared:
                return False
            if owner is None:
                return declared
            if (owner.name, value.id) in seen:
                return True  # an accumulator is decided by its other bindings
            bound, complete = self.bindings(value.id, owner)
            if declared and not bound:
                return True
            # A parameter the body rebinds holds an integer only while every rebinding does as well.
            marked = seen | {(owner.name, value.id)}
            return complete and bool(bound) and all(self.integer(e, h, marked) for e, h in bound)
        return False

    def real(self, value: ast.expr, owner: ast.FunctionDef, seen: frozenset[tuple[str, str]] = frozenset()) -> bool:
        """Whether ``value`` is provably a real number: a float literal, a division, a math function, a real
        parameter, a kept helper that returns one, or a name one of whose bindings is real (an integer mixed with
        a real is real). A call that is none of these is not provable."""
        if isinstance(value, ast.Constant):
            return isinstance(value.value, float)
        if isinstance(value, ast.Call):
            name = call_name(value)
            if name in REAL_FUNCTIONS:
                return True
            if name in SELECTING_FUNCTIONS:
                return any(self.real(a, owner, seen) for a in value.args)
            mark = ("call", name or "")
            return mark not in seen and any(self.real(e, h, seen | {mark}) for e, h in self.callee_returns(value))
        if isinstance(value, ast.BinOp):
            return (
                isinstance(value.op, ast.Div)
                or self.real(value.left, owner, seen)
                or self.real(value.right, owner, seen)
            )
        if isinstance(value, ast.UnaryOp):
            return self.real(value.operand, owner, seen)
        if isinstance(value, ast.IfExp):
            return self.real(value.body, owner, seen) or self.real(value.orelse, owner, seen)
        if isinstance(value, ast.Name) and (owner.name, value.id) not in seen:
            scalars, symbols = self.maps(owner)
            if value.id in scalars:
                return scalars[value.id].dtype.startswith(("float", "bfloat"))
            if value.id in symbols:
                return False
            marked = seen | {(owner.name, value.id)}
            return any(self.real(e, h, marked) for e, h in self.bindings(value.id, owner)[0])
        return False
