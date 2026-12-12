# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compound extents, pinned extent scalars, size locals, and the calls DaCe cannot replace."""

import ast
import copy
import dataclasses
from collections.abc import Callable, Sequence

from hpcagent_bench.translators.numpyto_c.dace.reshape import NormalizeReshape
from hpcagent_bench.translators.numpyto_c.dace.rewrites import indent_block, is_symbol_expr
from hpcagent_bench.translators.numpyto_common.ast_build import (
    expr_of,
    literal_loads,
    name_,
    reads_any,
    store_,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import IDENT_RE
from hpcagent_bench.translators.numpyto_common.frontend import fold_shape_expr
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from hpcagent_bench.translators.numpyto_common.lib_nodes.call_args import np_call_attr
from hpcagent_bench.translators.numpyto_common.numpy_desugar import (
    expr_rank,
)
from hpcagent_bench.translators.numpyto_common.ordered import OrderedSet

__all__ = [
    "INLINE_ALIAS_ROUNDS",
    "SHAPE_ARG_INDEX",
    "HoistCompoundExtents",
    "LowerCallsDaceCannotReplace",
    "StripIdentityIntCasts",
    "constant_int_locals",
    "fold_expr",
    "freeze_pinned_extent_scalars",
    "freeze_shape_only_parameters",
    "frozen_extent",
    "hoist_compound_extents",
    "kwarg_value",
    "loop_induction_symbols",
    "mintable_int_locals",
    "once_bound_locals",
    "reshape_argument",
    "scan_size_assigns",
    "shape_argument",
    "shape_base_ids",
    "shape_ident_candidates",
    "shape_reaching_names",
]


#: Where each ALLOCATION call keeps the shape the caller asked for. ``reshape`` is handled
#: separately below: DaCe NAMES the container it builds after the shape EXPRESSION --
#: ``batch_size * oh * ow`` becomes ``batch_size_oh_times_ow`` -- and then wants a symbol of that
#: same name, which is the "Cannot create symbol X, the name is used by a data descriptor"
#: refusal. A shape that is one plain name gives it nothing to mint.
SHAPE_ARG_INDEX = {"zeros": 0, "empty": 0, "ones": 0, "full": 0}


def reshape_argument(node: ast.AST) -> ast.expr | None:
    """The shape argument of a ``reshape`` call only -- the one place hoisting is needed.

    An ALLOCATION takes a compound extent happily (``np.zeros((N, m + 1))`` always worked). It is
    ``reshape`` that makes DaCe name the container after the expression and then collide with it, so
    hoisting anywhere else would mint symbols that buy nothing.

    The shape is always the LAST argument, one tuple/list: :class:`NormalizeReshape` runs before
    this and leaves every reshape call in exactly that form, whether it started as the method
    (``x.reshape(a, b)``, one arg after normalizing) or the function (``np.reshape(x, a, b)``, two
    -- the receiver stays first). Indexing a fixed position instead read the receiver as the shape
    for the method form and refused every kernel that reshapes by method rather than by function.
    """
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "reshape"
        and node.args
        and isinstance(node.args[-1], (ast.Tuple, ast.List))
    ):
        return node.args[-1]
    return None


def shape_argument(node: ast.AST) -> ast.expr | None:
    """The shape argument of an allocation or reshape call, or None."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return None
    if node.func.attr == "reshape":
        return reshape_argument(node)
    index = SHAPE_ARG_INDEX.get(node.func.attr)
    if index is None or len(node.args) <= index:
        return None
    return node.args[index]


class HoistCompoundExtents(ast.NodeTransformer):
    """Give every compound shape expression a NAME, so promotion can turn it into one symbol.

    Hoisting alone is not enough and was measured not to be: the hoisted name must also be
    PROMOTED, which needs every ``.shape`` read already resolved (see :class:`ResolveShapeReads`)
    because :func:`plan_size_promotion` is all-or-nothing.

    The definition goes at TOP LEVEL, before the first statement that uses it: a use can sit inside
    a loop while another sits after it, so defining at the point of first use would leave the second
    undefined. Only expressions over names already defined before that statement are hoisted --
    anything else would move a read above its write.
    """

    __slots__ = ("known", "names", "plan")

    def __init__(self, known: set[str]) -> None:
        self.known = known
        self.names: dict[str, str] = {}
        self.plan: list[tuple[int, str, ast.expr]] = []  # statement index to define before, name, expression

    def collect(self, fn_ast: ast.FunctionDef) -> None:
        """Collect the compound extents of the function's shapes that need a name."""
        defined = set(self.known)
        for index, stmt in enumerate(fn_ast.body):
            for node in walk_nodes(stmt):
                shape = reshape_argument(node)
                if shape is None:
                    continue
                for element in shape.elts if isinstance(shape, ast.Tuple) else [shape]:
                    if not isinstance(element, ast.BinOp) or not is_symbol_expr(element, defined):
                        continue
                    text = ast.unparse(element)
                    if text not in self.names:
                        self.names[text] = f"__hpcagent_bench_extent{len(self.names)}"
                        self.plan.append((index, self.names[text], element))
            for node in walk_nodes(stmt):
                if isinstance(node, ast.Assign):
                    defined.update(t.id for t in node.targets if isinstance(t, ast.Name))

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Replace each named compound extent of a shape argument with its name."""
        self.generic_visit(node)
        # Collected from reshape, but substituted in EVERY shape: the allocation and the reshape
        # must name the same symbol or DaCe cannot see they are the same extent -- measured, it
        # reports "[__extent0, 96] into [oh*ow*batch_size, 96]" and refuses the write.
        shape = shape_argument(node)
        if shape is None:
            return node
        elements = shape.elts if isinstance(shape, ast.Tuple) else [shape]
        for position, element in enumerate(elements):
            name = self.names.get(ast.unparse(element)) if isinstance(element, ast.BinOp) else None
            if name is not None:
                elements[position] = ast.copy_location(name_(name), element)
        return node


def hoist_compound_extents(fn_ast: ast.FunctionDef, known: set[str]) -> ast.FunctionDef:
    """Name every compound shape expression, defining each above the first statement that uses it."""
    hoister = HoistCompoundExtents(known)
    hoister.collect(fn_ast)
    if not hoister.plan:
        return fn_ast
    fn_ast = hoister.visit(fn_ast)
    for index, name, element in reversed(hoister.plan):
        definition = ast.Assign(targets=[store_(name)], value=copy.deepcopy(element))
        fn_ast.body.insert(index, ast.copy_location(definition, fn_ast.body[index]))
    ast.fix_missing_locations(fn_ast)
    return fn_ast


def shape_base_ids(node: ast.expr) -> set[int]:
    """``id()`` of every Name read as ``<x>.shape`` -- x is a DIMENSION source, never an integer value."""
    return {
        id(a.value)
        for a in walk_nodes(node)
        if isinstance(a, ast.Attribute) and a.attr == "shape" and isinstance(a.value, ast.Name)
    }


def shape_reaching_names(body: ast.expr, direct: set[str]) -> set[str]:
    """Names whose VALUE reaches a shape, following assignments -- not only the names written in one.

    conv2d_instance_norm_divide reads its stride, padding and dilation out of manifest scalars,
    derives the convolution's output extents from them (``oh = (height + 2*ph - dh*(ks - 1) - 1) //
    sh + 1``), and reshapes the im2col patch to ``(batch * oh * ow, in_per_group)``. Every name in
    that shape is a local, so a syntactic scan of the shape finds nothing, the scalars stay runtime
    data, and DaCe refuses the extent -- a data descriptor cannot be a shape.

    The seed must NOT be filtered by the rebound names. A rebound name cannot become a dc.symbol,
    which is a fact about what may be PROMOTED; as a HOP from a scalar to an extent it is perfectly
    good, and dropping it cuts every chain at its first local.

    A ``.shape`` receiver is skipped. It names a DIMENSION SOURCE rather than an integer value, so
    following it drags whole arrays in and makes an array alias read as a size expression.
    """
    assigns: dict[str, list[ast.expr]] = {}
    for node in walk_nodes(body):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            assigns.setdefault(node.targets[0].id, []).append(node.value)
    reaching = set(direct)
    frontier = list(direct)
    while frontier:
        for rhs in assigns.get(frontier.pop(), ()):
            bases = shape_base_ids(rhs)
            for sub in walk_nodes(rhs):
                if isinstance(sub, ast.Name) and id(sub) not in bases and sub.id not in reaching:
                    reaching.add(sub.id)
                    frontier.append(sub.id)
    return reaching


def freeze_pinned_extent_scalars(kir: KernelIR) -> KernelIR:
    """Substitute the value of every manifest-pinned integer scalar that reaches an EXTENT.

    A benchmark pins each scalar to ONE value across S/M/L/XL, so a scalar an extent depends on is a
    compile-time constant however the reference spells it. Promoting it to a dc.symbol instead was
    measured and does not work: the manifest declares conv2d_instance_norm_divide's output as
    ``(batch, out_channels, height - kernel_size + 1, width - kernel_size + 1)``, which is the
    convolution's general extent formula ALREADY EVALUATED at stride 1, padding 0, dilation 1. Left
    symbolic, the body computes ``int_floor(2*conv_padding - conv_dilation*(kernel_size - 1) +
    height - 1, conv_stride) + 1`` and nothing can prove the two equal -- the parse refuses the
    write to ``out``. A symbol only agrees when the declared shapes name that same symbol, which is
    the case the direct scan already handles.

    The scalar stays a PARAMETER of the emitted program, so the binding and the ABI are unchanged;
    it is simply no longer read. Floats are excluded: an extent is an integer, and a float scalar
    reached through the chain is a tolerance or a scale, not a size.

    Only a scalar that reaches an extent INDIRECTLY, through a chain of local assignments, is
    frozen. One the body spells DIRECTLY in a shape or a slice bound is promoted to a dc.symbol by
    the scan in :func:`emit_dace` instead, and the manifest value is test DATA there, not a
    compile-time constant: cloudsc's ``za_col = za[jk - 1, kidia - 1:kfdia]`` became
    ``za[jk - 1, 1 - 1:0]``, an empty range that builds, runs and computes nothing. The measured
    conv case below needs the fold precisely because it is indirect -- no shape argument names the
    scalar, only the ``//``-derived locals do, and nothing can fold those back to the declaration.

    Two further names are never substituted, and both were caught as regressions rather than
    predicted:

    * one a DECLARED ARRAY SHAPE mentions. nbody declares ``KE: (Nt + 1,)`` and also lists ``Nt``
      under scalars, so ``Nt`` has to be a dc.symbol -- the existing direct scan promotes it. Give
      the body the literal instead and the declaration still says ``Nt + 1`` while the body says
      ``1``; the frontend answers "Cannot reassign value to variable KE".
    * one that IS a declared array. cfd lists ``neigh`` under scalars AND under arrays with shape
      ``(ncells, 4)``. It is an array; substituting a scalar's value for it replaces the array with
      an integer, and a local derived from it becomes an undefined name.
    """
    scalars = {s.name: s for s in kir.scalars}
    if not scalars:
        return kir
    declared = {a.name for a in kir.arrays}
    for array in kir.arrays:
        for token in array.shape:
            declared.update(IDENT_RE.findall(str(token)))
    probe = NormalizeReshape().visit(copy.deepcopy(kir.tree))
    seeds: set[str] = set()
    for node in walk_nodes(probe):
        shape_arg = shape_argument(node)
        if shape_arg is None:
            continue
        elements = shape_arg.elts if isinstance(shape_arg, (ast.Tuple, ast.List)) else [shape_arg]
        for element in elements:
            seeds.update(n.id for n in walk_nodes(element) if isinstance(n, ast.Name))
    frozen: dict[str, int] = {}
    for name in shape_reaching_names(probe, seeds) - seeds:
        if name not in scalars or name in declared:
            continue
        desc = scalars[name]
        if desc.dtype.startswith(("int", "uint")) and type(desc.value) is int:
            frozen[name] = desc.value
    if not frozen:
        return kir
    tree = literal_loads(frozen).visit(copy.deepcopy(kir.tree))
    ast.fix_missing_locations(tree)
    return dataclasses.replace(kir, tree=tree)


def freeze_shape_only_parameters(kir: KernelIR) -> KernelIR:
    """Spell every :attr:`KernelIR.shape_only_consts` name as its literal in the declared shapes.

    Such a name reaches the emitted program through one declared extent and nowhere else, so the
    scan in :func:`emit_dace` mints a free dc.symbol for it -- a symbol the body can never mention,
    and therefore one no write to that array can ever be proved against. conv_depthwise_separable_2d
    declares ``out`` through ``dilation`` and computes it through the pinned scalar
    ``depthwise_dilation``, which :func:`freeze_pinned_extent_scalars` has already turned into ``1``:
    the frontend is then asked to broadcast ``height - kernel_size + 1`` into
    ``height - dilation * (kernel_size - 1)`` and refuses. Freezing the one spelling and not the
    other is what makes the two extents unprovable, so both are frozen.

    Shapes only. The body never names one of these, the signature never takes one, and the
    manifest binds it to the same value for every preset -- so the ABI and the numbers are the
    same either way, and only the proof obligation changes.
    """
    if not kir.shape_only_consts:
        return kir
    values = {name: int(value) for name, value in kir.shape_only_consts.items()}
    arrays = [dataclasses.replace(a, shape=tuple(frozen_extent(s, values) for s in a.shape)) for a in kir.arrays]
    # The body too: once helpers are kept, the buffer the kernel allocates for a helper argument is
    # spelled off the same declared extent, and freezing only the declaration left mlp's ``w1`` at
    # ``[C_in, 30000]`` against a ``[N, S0]`` argument buffer dace could not relate to it.
    tree = ast.fix_missing_locations(literal_loads(values).visit(copy.deepcopy(kir.tree)))
    return dataclasses.replace(kir, arrays=arrays, tree=tree)


def frozen_extent(dim: str, values: dict[str, int]) -> str:
    """One declared extent with every ``values`` name replaced by its literal; unchanged if unparsable."""
    text = str(dim)
    if not any(ident in values for ident in IDENT_RE.findall(text)):
        return text
    try:
        tree = literal_loads(values).visit(ast.parse(text, mode="eval"))
    except SyntaxError:
        return text
    return ast.unparse(ast.fix_missing_locations(tree))


def shape_ident_candidates(fn_ast: ast.FunctionDef, known: set[str]) -> set[str]:
    """Identifiers in an np.zeros/empty/ones shape arg not already array/scalar/symbol -- promotion candidates."""
    names: set[str] = set()
    for node in walk_nodes(fn_ast):
        shape_arg = shape_argument(node)
        if shape_arg is not None:
            shape_bases = shape_base_ids(shape_arg)
            for sub in walk_nodes(shape_arg):
                if isinstance(sub, ast.Name) and id(sub) not in shape_bases and sub.id not in known:
                    names.add(sub.id)
    return names


def scan_size_assigns(
    fn_ast: ast.FunctionDef, targets: set[str]
) -> tuple[dict[str, ast.expr], list[str], OrderedSet[str]]:
    """For each name in targets: its first (defining) RHS, def order, and which names are reassigned.

    Only a name whose every store is a plain ``name = ...`` has a definition. One also stored as a
    counter, a loop target or a tuple target (``n += 1``) holds a path-dependent value and is left out:
    inlined as its first value, or promoted to a symbol bound to it, every read after the update is wrong.
    """
    first_rhs: dict[str, ast.expr] = {}
    order: list[str] = []
    counts: dict[str, int] = {}
    plain: set[int] = set()
    mutated: set[str] = set()
    for node in walk_nodes(fn_ast):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            plain.add(id(node.targets[0]))
            if nm in targets:
                counts[nm] = counts.get(nm, 0) + 1
                if nm not in first_rhs:
                    first_rhs[nm] = node.value
                    order.append(nm)
        elif (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id in targets
            and id(node) not in plain
        ):
            mutated.add(node.id)
    order = [nm for nm in order if nm not in mutated]
    first_rhs = {nm: first_rhs[nm] for nm in order}
    # Ordered: the caller PREPENDS one ``<nm>_iter = <nm>`` statement per reassigned name to the
    # emitted body, so this order is statement order in the generated program.
    reassigned = OrderedSet(nm for nm, c in counts.items() if c > 1 and nm not in mutated)
    return first_rhs, order, reassigned


def once_bound_locals(fn_ast: ast.FunctionDef, known: set[str]) -> set[str]:
    """Body locals bound EXACTLY once and never written through a subscript.

    One binding is what makes a name substitutable at all: a second one, or an ``x[...] = ...``,
    makes the name data whose value depends on where in the body it is read.
    """
    bindings: dict[str, int] = {}
    stored: set[str] = set()
    for node in walk_nodes(fn_ast):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bindings[node.id] = bindings.get(node.id, 0) + 1  # every rebinding: assign, augassign, for, walrus
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name):
            stored.add(node.value.id)  # ``x[...] = ...`` is data, and a name cannot be both data and symbol
    return {nm for nm, count in bindings.items() if count == 1 and nm not in stored and nm not in known}


def constant_int_locals(fn_ast: ast.FunctionDef, known: set[str]) -> set[str]:
    """Body locals bound ONCE to a CONSTANT integer expression -- inlinable as that constant.

    dace folds such a local inside arithmetic, but NOT in a slice bound: a local ``IC = 2``
    reaches ``strx[IC:N_I - 2]`` as data and the frontend mints ``__sym_IC`` for it, which it then
    cannot prove equal to the ``__sym_IM2`` minted for the ``IM2 = 0`` two lines above -- two
    windows of one array that differ by a constant come out as unrelated extents. Substituting the
    literal is what the numpy reference already means, and leaves the frontend one expression.

    Distinct from :func:`mintable_int_locals`, which requires the definition to READ a symbol:
    minting a dc.symbol for a constant only adds one the caller then has to bind, while inlining it
    adds nothing at all.
    """
    once = once_bound_locals(fn_ast, known)
    first_rhs, order, unused = scan_size_assigns(fn_ast, once)
    return {
        nm
        for nm in order
        if is_symbol_expr(first_rhs[nm], set())
        and not any(
            isinstance(sub, ast.Name) or (isinstance(sub, ast.Constant) and isinstance(sub.value, bool))
            for sub in walk_nodes(first_rhs[nm])
        )
    }


def mintable_int_locals(fn_ast: ast.FunctionDef, symbols: set[str], known: set[str]) -> set[str]:
    """Body locals bound ONCE to an integer expression over declared symbols -- mintable as dc.symbols.

    Seeding promotion from shape arguments alone leaves ``k = K`` a scalar transient, and dace's
    frontend then mints a FRESH symbol for it that it never unifies with the one it came from --
    ``[__sym_k_0]`` into ``[K]``, the largest refusal class in the generated corpus. A name minted
    here keeps the one spelling both sides agree on.

    Atoms are the DECLARED SYMBOLS, never the wider ``known``: an array (``B = A``) and a float
    scalar (``c = 2 * alpha``) both read as integer symbol expressions against ``known``, and either
    one minted as an int64 symbol is a wrong answer rather than a refusal.
    """
    first_rhs, order, unused = scan_size_assigns(fn_ast, once_bound_locals(fn_ast, known))
    cand: set[str] = set()
    while True:  # least fixed point: a name qualifies once every name its definition reads does
        atoms = symbols | cand
        # Reading a symbol is required, not just being integer: dace folds a literal-valued local
        # (``vl = 64``) already, so minting one only adds a symbol the caller then has to bind.
        grown = {
            nm
            for nm in order
            if nm not in cand and is_symbol_expr(first_rhs[nm], atoms) and reads_any(first_rhs[nm], atoms)
        }
        if not grown:
            return cand
        cand |= grown


class StripIdentityIntCasts(ast.NodeTransformer):
    """Drop ``int(...)`` where the operand is already an integer symbol expression.

    Every dc.symbol is minted int64 and :func:`is_symbol_expr` admits only integer-valued forms,
    so the cast computes nothing -- but it hides an alias from the inliner, which is what costs the
    kernel. warpx_field_gather's ``o = int(depos_order)`` stayed a body local; ``__inl1_o + 1`` then
    reached one allocation as an expression over the minted ``__sym___inl1_o`` and another as the
    whole-expression symbol ``__sym___inl1_o_plus_1``, and the frontend cannot prove one equals the
    other. With the cast gone ``o`` folds to ``depos_order`` and both spellings become the same one.

    Only that case: ``int()`` on a float is a truncation and its operand fails ``is_symbol_expr``,
    so it is left alone.
    """

    __slots__ = ("symbols",)

    def __init__(self, symbols: set[str]) -> None:
        self.symbols = symbols

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Drop an ``int(...)`` of an integer symbol expression."""
        self.generic_visit(node)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "int"
            and len(node.args) == 1
            and not node.keywords
            and is_symbol_expr(node.args[0], self.symbols)
        ):
            return node.args[0]
        return node


def loop_induction_symbols(fn_ast: ast.FunctionDef) -> OrderedSet[str]:
    """Names bound by ``for <name> in range(...)`` -- symbols to dace, not data.

    An induction variable is an atom the alias inliner must count as symbolic, or a scalar derived
    from one stays a body local and lands in a slice bound as DATA. dace then mints a fresh symbol
    for the whole bound and has nothing left to relate it to the start: conv3d's
    ``padded_g[:, icg, iz0:iz0 + span_d]`` came out as an extent
    ``-__sym___inl1_iz0 + __sym___inl1_iz0_plus_depth_1_kernel_size_1_1_1_1_1``, which the frontend
    cannot prove equal to the accumulator's ``depth - kernel_size + 1``. With ``iz0 = kz * 1``
    folded to its induction variable the extent is the span expression itself, spelled once.
    """
    names: OrderedSet[str] = OrderedSet()
    for node in walk_nodes(fn_ast):
        if (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
        ):
            names.add(node.target.id)
    return names


#: Bound on alias-inliner rounds; each exposes names one definition deeper.
INLINE_ALIAS_ROUNDS = 25


def fold_expr(node: ast.expr) -> ast.expr:
    """Fold an integer expression AST through :func:`fold_shape_expr`; unchanged if it will not parse."""
    try:
        return ast.parse(fold_shape_expr(ast.unparse(node)), mode="eval").body
    except SyntaxError:
        return node


def kwarg_value(node: ast.Call, name: str, position: int) -> ast.expr | None:
    """The argument bound to ``name``, whether it was passed by keyword or at ``position``."""
    for kw in node.keywords:
        if kw.arg == name:
            return kw.value
    return node.args[position] if len(node.args) > position else None


class LowerCallsDaceCannotReplace(ast.NodeTransformer):
    """Rewrite the calls the DaCe frontend has no replacement for into something dace replaces.

    dace covers 90 numpy ufuncs and ~150 named functions; what it does not cover it turns into a
    callback, and a callback is not a kernel -- it is a Python call the code generator cannot see
    into, schedule, or type. Six spellings in the corpus land there, and each has an exact
    equivalent dace does implement:

    ``np.take``          a plain subscript -- dace already lowers an index-array gather
    ``np.add.at``        the scatter loop it is defined as; sequential, because the indices repeat
    ``np.searchsorted``  the binary search, NOT a scan: xsbench looks up tens of thousands of edges
    ``np.linalg.norm``   ``sqrt(dot(v, v))``, which reaches the BLAS ``Dot`` library node
    ``np.fft.fftfreq``   its closed form; it is a frequency ladder, not a transform
    ``np.round``         floor-and-correct, keeping numpy's round-HALF-TO-EVEN

    A form outside what each handler proves is left alone rather than guessed at: the parse then
    fails on the callback, which is the honest outcome. Runs before the ``.shape`` passes so the
    extents these emit are resolved with every other one.
    """

    __slots__ = ("changed", "complex_arrays", "counter", "prelude", "ranks")

    def __init__(self, ranks: dict[str, int], complex_arrays: set[str] | None = None) -> None:
        self.ranks = ranks
        self.complex_arrays = complex_arrays or set()
        self.counter = 0
        self.prelude: list[ast.stmt] = []
        self.changed = False

    def temp(self, stem: str) -> str:
        """A fresh temporary name with ``stem``."""
        self.counter += 1
        return f"__{stem}{self.counter - 1}"

    def bind(self, stem: str, value: ast.expr) -> ast.Name:
        """Evaluate ``value`` once into a fresh name -- these lowerings read their operand twice."""
        name = self.temp(stem)
        self.prelude.append(ast.Assign(targets=[store_(name)], value=value))
        return name_(name)

    def block(self, stmts: Sequence[ast.stmt]) -> list[ast.stmt]:
        """Visit one statement list, splicing each statement's prelude in above it."""
        out: list[ast.stmt] = []
        for stmt in stmts:
            outer, self.prelude = self.prelude, []
            scattered = self.scatter_loop(stmt)
            lowered: ast.stmt | list[ast.stmt] = self.visit(stmt) if scattered is None else scattered
            out.extend(self.prelude)
            out.extend(lowered if isinstance(lowered, list) else [lowered])
            self.prelude = outer
        for stmt in out:
            ast.fix_missing_locations(stmt)
        return out

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        """Lower the calls of the function body."""
        node.body = self.block(node.body)
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        """Lower the calls of a for loop's iterable and bodies."""
        node.iter = self.visit(node.iter)
        node.body, node.orelse = self.block(node.body), self.block(node.orelse)
        return node

    def visit_While(self, node: ast.While | ast.If) -> ast.AST:
        """Lower the calls of a while or if test and bodies; a while test that hoists a call is refused."""
        hoisted = len(self.prelude)
        node.test = self.visit(node.test)
        if isinstance(node, ast.While) and len(self.prelude) > hoisted:
            raise NotImplementedError(f"while test {ast.unparse(node.test)}: a hoisted call would not re-run per trip")
        node.body, node.orelse = self.block(node.body), self.block(node.orelse)
        return node

    visit_If = visit_While

    def scatter_loop(self, stmt: ast.stmt) -> list[ast.stmt] | None:
        """``np.add.at(a, idx, v)`` -> the loop nest it is defined as, or None if not one.

        A statement, never an expression: ``add.at`` returns nothing and exists precisely because
        ``a[idx] += v`` drops every repeat. The indices DO repeat here -- lulesh scatters element
        forces onto shared nodes -- so the loop stays sequential and accumulates each one.

        numpy evaluates the index and the value once, before the first write. A non-Name operand
        (vexx_k's ``ikb.ravel()``) is bound to a local above the loop, so it is neither re-run per
        element nor parsed as ``expr[k]`` with the subscript binding tighter than the expression.
        """
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
            return None
        call = stmt.value
        func = call.func
        if not (isinstance(func, ast.Attribute) and func.attr == "at" and isinstance(func.value, ast.Attribute)):
            return None
        base = func.value
        if not (is_numpy_module(base.value) and base.attr == "add"):
            return None
        if len(call.args) != 3:
            return None
        target, index, value = call.args
        rank = expr_rank(index, self.ranks)
        value_rank = expr_rank(value, self.ranks)
        if rank is None or rank < 1 or value_rank is None:
            return None
        stem = self.temp("scatter")
        index_name = self.operand_name(f"{stem}_idx", index)
        value_name = self.operand_name(f"{stem}_val", value)
        iters = [f"{stem}_{k}" for k in range(rank)]
        at = ", ".join(iters)
        element = value_name if value_rank == 0 else f"{value_name}[{at}]"
        body = f"{ast.unparse(target)}[{index_name}[{at}]] += {element}"
        for depth in reversed(range(rank)):
            body = f"for {iters[depth]} in range({index_name}.shape[{depth}]):\n" + indent_block(body)
        self.changed = True
        return [ast.copy_location(new, stmt) for new in ast.parse(body).body]

    def operand_name(self, name: str, value: ast.expr) -> str:
        """``value``'s own name when it is a bare Name, else ``name`` bound to it once in the prelude."""
        if isinstance(value, ast.Name):
            return value.id
        self.prelude.append(ast.Assign(targets=[store_(name)], value=value))
        return name

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Lower a NumPy call DaCe cannot replace through its handler."""
        self.generic_visit(node)
        name = np_call_attr(node.func)
        handlers: dict[str, Callable[[ast.Call], ast.expr | None]] = {
            "take": self.take,
            "round": self.round_half_to_even,
            "searchsorted": self.searchsorted,
            "linalg.norm": self.norm,
            "fft.fftfreq": self.fftfreq,
        }
        handler = None if name is None else handlers.get(name)
        if handler is None:
            return node
        lowered = handler(node)
        if lowered is None:
            return node
        self.changed = True
        return ast.copy_location(lowered, node)

    def take(self, node: ast.Call) -> ast.expr | None:
        """``np.take(a, i, axis=k)`` -> ``a[:, .., i]``. dace lowers an index-array gather already.

        An absent axis flattens ``a`` first, so it is only the same subscript when ``a`` is already
        rank 1 -- otherwise this leaves the call alone rather than silently gathering a wrong axis.
        """
        if len(node.args) < 2:
            return None
        if any(k.arg not in (None, "axis") for k in node.keywords):
            return None  # out=/mode= change semantics this rewrite does not reproduce
        source, index = node.args[0], node.args[1]
        axis = kwarg_value(node, "axis", 2)
        if axis is None:
            if not (isinstance(source, ast.Name) and self.ranks.get(source.id) == 1):
                return None
            leading = 0
        elif isinstance(axis, ast.Constant) and isinstance(axis.value, int) and axis.value >= 0:
            leading = axis.value
        else:
            return None
        return expr_of(f"{ast.unparse(source)}[{', '.join([':'] * leading + [ast.unparse(index)])}]")

    def round_half_to_even(self, node: ast.Call) -> ast.expr | None:
        """``np.round(x)`` -> floor-and-correct. numpy rounds a HALF to the EVEN neighbour.

        ``floor(x + 0.5)`` alone disagrees on every exact half -- 2.5 goes to 3 where numpy gives 2 --
        and histogram_equalization feeds the result to a lookup table the oracle compares elementwise.
        """
        if len(node.args) != 1 or node.keywords:
            return None
        value = self.bind("round_x", node.args[0])
        up = self.bind("round_up", expr_of(f"np.floor({ast.unparse(value)} + 0.5)"))
        return expr_of(
            f"np.where(({ast.unparse(up)} - {ast.unparse(value)} == 0.5) & "
            f"(np.mod({ast.unparse(up)}, 2.0) != 0.0), {ast.unparse(up)} - 1.0, {ast.unparse(up)})"
        )

    def norm(self, node: ast.Call) -> ast.expr | None:
        """``np.linalg.norm(v)`` -> the 2-norm of the flattened operand, which is what it is defined as.

        With neither ``ord`` nor ``axis`` numpy returns the 2-norm of ``v.ravel()`` at ANY rank, so
        the lowering holds for the rank-3 fragment ls3df passes as much as for a vector. A rank-1
        operand goes through ``np.dot``, which dace expands to its BLAS ``Dot`` library node -- but only
        when it is PROVABLY real. Everything else takes ``sum(abs(v) ** 2)``, numpy's own definition
        and the only form that also holds for a complex operand: ``v * v`` and ``dot(v, v)`` both drop
        the conjugate there and return a different number.

        Anything with an ``ord`` or an ``axis`` asks for a different quantity and is left alone.
        """
        if len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Name):
            return None
        name = node.args[0].id
        if self.ranks.get(name) == 1 and name not in self.complex_arrays:
            return expr_of(f"np.sqrt(np.dot({name}, {name}))")
        return expr_of(f"np.sqrt(np.sum(np.abs({name}) ** 2))")

    def fftfreq(self, node: ast.Call) -> ast.expr | None:
        """``np.fft.fftfreq(n, d)`` -> its closed form: a frequency ladder, not a transform.

        The second half of the ladder is NEGATIVE -- bin ``k`` past the midpoint stands for ``k - n``
        -- which is the whole content of the function and the part a naive ``arange / (n * d)` drops.
        """
        if not node.args:
            return None
        count = ast.unparse(node.args[0])
        spacing = kwarg_value(node, "d", 1)
        step = "1.0" if spacing is None else ast.unparse(spacing)
        ladder = self.bind("fftfreq_k", expr_of(f"np.arange({count})"))
        k = ast.unparse(ladder)
        return expr_of(f"np.where({k} < ({count} + 1) // 2, {k}, {k} - {count}) / ({count} * {step})")

    def searchsorted(self, node: ast.Call) -> ast.expr | None:
        """``np.searchsorted(a, v, side)`` -> a binary search per element of ``v``.

        A binary search, not a linear count: numpy's is O(log n) per element and xsbench looks up a
        unionized grid of tens of thousands of edges. Counting would return the same indices and
        change the kernel's complexity class, which is the one thing a benchmark may not do.

        ``side='left'`` counts the entries STRICTLY below the value, ``'right'`` those at or below --
        one comparison apart, and that difference is exactly what a bin lookup's ``- 1`` relies on.
        """
        operands = [a for a in node.args[:2] if isinstance(a, ast.Name)]
        if len(operands) < 2:
            return None
        table, values = ast.unparse(operands[0]), ast.unparse(operands[1])
        if self.ranks.get(operands[0].id) != 1 or self.ranks.get(operands[1].id) != 1:
            return None
        side_node = kwarg_value(node, "side", 2)
        side = "left" if side_node is None else (side_node.value if isinstance(side_node, ast.Constant) else None)
        if side not in ("left", "right"):
            return None
        stem = self.temp("bisect")
        below = "<=" if side == "right" else "<"
        self.prelude.extend(
            ast.parse(
                f"{stem} = np.zeros({values}.shape[0], dtype=np.int64)\n"
                f"for {stem}_i in range({values}.shape[0]):\n"
                f"    {stem}_lo = 0\n"
                f"    {stem}_hi = {table}.shape[0]\n"
                f"    while {stem}_lo < {stem}_hi:\n"
                f"        {stem}_mid = ({stem}_lo + {stem}_hi) // 2\n"
                f"        if {table}[{stem}_mid] {below} {values}[{stem}_i]:\n"
                f"            {stem}_lo = {stem}_mid + 1\n"
                f"        else:\n"
                f"            {stem}_hi = {stem}_mid\n"
                f"    {stem}[{stem}_i] = {stem}_lo\n"
            ).body
        )
        return name_(stem)
