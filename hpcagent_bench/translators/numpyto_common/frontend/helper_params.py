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
from hpcagent_bench.translators.numpyto_common.frontend.inlining import collect_assigned_names
from hpcagent_bench.translators.numpyto_common.frontend.shapes import (
    assigns_to,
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
    "bound_names",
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
    """The value of the one assignment naming ``name`` as a target in ``fn``, else ``None``; any other
    binding form (augment, unpack, loop, walrus) counts as a second value.
    """
    stores = store_count(fn, name)
    bound = [s.value for s in assigns_to(fn, name)]
    return bound[0] if len(bound) == 1 and stores == 1 else None


def boolean_valued_argument(
    arg: ast.expr, fn: ast.FunctionDef | None, sca_by: dict[str, ScalarDesc], depth: int = 0
) -> bool:
    """Whether ``arg`` is a PREDICATE (comparison, and/or/not, or local bound to one), so a helper
    parameter is typed logical rather than falling to the float64 default. Checked before
    :func:`integer_valued_argument`. Narrow by construction.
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
    arg: ast.expr,
    fn: ast.FunctionDef | None,
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    depth: int = 0,
) -> bool:
    """Whether ``arg`` is integer arithmetic over shape symbols, int scalars and int literals (``/``
    excluded: true division is float). Types an extent argument as integer rather than float64.
    """
    if depth > MAX_ARG_DEPTH:
        return False
    if isinstance(arg, ast.Constant):
        return isinstance(arg.value, int) and not isinstance(arg.value, bool)
    if isinstance(arg, ast.Name):
        if arg.id in sym_by:
            return True
        scalar = sca_by.get(arg.id)
        if scalar is not None:
            return str(scalar.dtype).startswith("int")
        if fn is None:
            return False
        # A local bound once to an integer expression: resolve through that binding.
        bound = once_bound_value(fn, arg.id)
        return bound is not None and integer_valued_argument(bound, fn, sca_by, sym_by, depth + 1)
    if isinstance(arg, ast.BinOp) and isinstance(arg.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)):
        return integer_valued_argument(arg.left, fn, sca_by, sym_by, depth + 1) and integer_valued_argument(
            arg.right, fn, sca_by, sym_by, depth + 1
        )
    if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, (ast.UAdd, ast.USub)):
        return integer_valued_argument(arg.operand, fn, sca_by, sym_by, depth + 1)
    # ``int(...)`` says so outright.
    return bool(
        isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "int" and len(arg.args) == 1
    )


def infer_helper_params(
    pnames: list[str],
    args: Sequence[ast.expr],
    arr_by: dict[str, ArrayDesc],
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    fn: ast.FunctionDef | None = None,
) -> tuple[list[ArrayDesc], list[ScalarDesc], list[SymbolDesc]]:
    """Split a helper's (param, call-arg) pairs into array/scalar/symbol descriptors; an array
    argument that is a caller temporary takes the compute dtype so pointer types agree.
    """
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
    renamed = bound_names(pnames, args, {d.name for d in descs(scalars, symbols)})
    arrays = [dataclasses.replace(a, shape=tuple(rename_dims(dim, renamed) for dim in a.shape)) for a in arrays]
    return arrays, scalars, symbols


def bound_names(pnames: list[str], args: Sequence[ast.expr], params: set[str]) -> dict[str, str]:
    """Caller name -> helper scalar/symbol parameter bound to it at this call site (so helper shape
    arithmetic speaks the helper's vocabulary).
    """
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
    """Rename each parameter or local of ``hfn`` that shares a name with one of its caller's names.

    Extents cross the call in both directions spelled in names, so a helper binding a caller
    name would read its own value or hand its own back. The helper's binding is renamed (its
    names are private, the caller's are the ABI); a parameter bound to the caller name it
    shares means the same on both sides. Only names an extent can be spelled in count (never
    arrays); ``held`` avoids re-resolving caller names.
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
    """Whether a call argument is a caller-allocated buffer (local, materialised expression or
    bounded window) rather than a caller parameter/subscript, so it takes the compute dtype.
    """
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
    """Whether every binding of ``name`` copies a parameter's buffer (copy/empty_like without dtype/
    slice/alias) and so keeps its storage dtype rather than the compute dtype.
    """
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
    """Refuse a helper whose scalar parameter is indexed in its own body (call-site inference
    fell through to float64 for an unresolvable argument).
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
    """Re-type, in place, every float scalar parameter ``hfn`` counts or subscripts with (a
    ``range()`` bound or a subscript index). Call-site inference can leave them float64; a
    declared ``double`` cannot be indexed or counted in C/Fortran.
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
