# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Render one kernel IR into a ``@dc.program``: signature, body and module-level declarations."""

import ast
import copy
import dataclasses
from collections.abc import Sequence
from typing import NamedTuple

from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_c.dace.extents import (
    INLINE_ALIAS_ROUNDS,
    LowerCallsDaceCannotReplace,
    freeze_pinned_extent_scalars,
    freeze_shape_only_parameters,
    hoist_compound_extents,
    loop_induction_symbols,
    shape_argument,
)
from hpcagent_bench.translators.numpyto_c.dace.reshape import (
    DesugarContractionFreeEinsum,
    DesugarReverseSlice,
    DesugarUnreplacedCalls,
    DivisibleStridedSpan,
    MaterializeDynamicFlip,
    MaterializeWrittenReshape,
    NormalizeReshape,
    ResolveInferredReshape,
)
from hpcagent_bench.translators.numpyto_c.dace.rewrites import (
    AnnotateEmptyDtype,
    BindMethodReceiver,
    DesugarChainedCompare,
    DesugarTernary,
    DropIdentityAsarray,
    DropSymbolAssign,
    FillOutputParamRealloc,
    FoldLiteralMath,
    PrecisionAllocations,
    ResolveZeros,
    RewriteBuiltinDtype,
    RewriteFrameworkDtype,
    ShapeToSymbol,
    SplitTupleAssign,
    array_annotation,
    dace_dtype,
    declare_unallocated_zeros_locals,
    is_symbol_expr,
)
from hpcagent_bench.translators.numpyto_c.dace.shape_reads import (
    BroadcastScalarWhere,
    CopyScalarAlias,
    ResolveShapeReads,
    float_names,
    widen_int_seeds,
)
from hpcagent_bench.translators.numpyto_c.dace.symbols import (
    SplitReassignedSize,
    body_allocated_shape,
    body_store_names,
    inline_slice_only_extents,
    inline_symbol_aliases,
    inline_transient_shape_scalars,
    materialize_strided_helper_args,
    names_logical_sparse,
    plan_size_promotion,
    spell_aranges_with_named_lengths,
    sympy_reserved,
    with_named_floor_extents,
)
from hpcagent_bench.translators.numpyto_c.dace.views import (
    DesugarAugAssign,
    DropRedundantSliceStore,
    PointwiseScatterToLoop,
    copy_view_bindings,
    dace_chained_assign_split,
    loop_target_ranks,
    mixed_view_names,
    settled_ranks,
    uniquify_nested_loop_targets,
    value_binding,
    version_reallocations,
    version_rebound_names,
    version_rebound_views,
    views_of_written_bases,
)
from hpcagent_bench.translators.numpyto_common.ast_build import (
    RenameNames,
    StripIntegerCasts,
    SubstituteLoads,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import IDENT_RE
from hpcagent_bench.translators.numpyto_common.frontend import PinnedValue, fold_shape_expr
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc, KernelIR, ScalarDesc, descs
from hpcagent_bench.translators.numpyto_common.lib_nodes import sympify_shape
from hpcagent_bench.translators.numpyto_common.lowering import lower
from hpcagent_bench.translators.numpyto_common.numpy_desugar import (
    desugar_for_python_backend,
    dtype_table_,
    kind_of_dtype_str,
    rank_table,
)
from hpcagent_bench.translators.numpyto_common.statement_desugar import (
    DesugarArrayIteration,
)

__all__ = [
    "ProgramParts",
    "RenderedProgram",
    "body_extent_names",
    "caller_side_recipe",
    "constant_seeded_parameters",
    "desugared_function",
    "exits_with_valueless_return",
    "folded_with_constants",
    "inline_exposed_aliases",
    "materialized_helper_args",
    "program_symbols",
    "redeclared_helper_return",
    "renamed_sympy_reserved",
    "render_program",
    "retired_unused_symbols",
    "without_docstring",
    "without_pinned_symbols",
    "without_valueless_returns",
]


@dataclasses.dataclass(slots=True)
class RenderedProgram:
    """One ``@dc.program``: its signature and body, plus what the MODULE has to declare for it.

    A module holds the kernel program and one program per kept helper, so the declarations are
    pooled: symbols, pinned constants and the renames a sympy collision forced are module-level
    facts, while ``params`` and ``body`` are the program's own.
    """

    name: str
    params: list[str]
    body: list[ast.stmt]
    symbol_names: list[str]
    #: Per-dimension binding recipe, evaluated by the CALLER. Only the kernel program has one --
    #: a helper's extents come from the shapes its call site passes, which dace resolves itself.
    symbol_defs: list[tuple[str, str]]
    renames: dict[str, str]
    pinned: dict[str, PinnedValue]
    needs_complex: bool


def exits_with_valueless_return(body: Sequence[ast.stmt]) -> bool:
    """Whether ``body`` ends in a ``return`` that carries no value."""
    return bool(body) and isinstance(body[-1], ast.Return) and body[-1].value is None


def without_valueless_returns(body: Sequence[ast.stmt]) -> list[ast.stmt]:
    """``body``, in TAIL position, with every ``return`` that carries no value structured away.

    :func:`numpyto_common.frontend.helper_specialize.rewrite_returns_to_outparam` closes a promoted-return helper
    with ``hret[:] = expr`` plus a bare ``return``, which is what the C and Fortran legs emit as a
    ``void`` out-param procedure. dace lowers any ``return`` into a ReturnBlock, and its codegen
    emits a nested program's blocks INLINE in the caller's function -- so that bare return becomes
    a C ``return;`` that leaves the CALLER. Every statement after the call site is skipped and the
    kernel computes a wrong answer in silence, which is how eigh_test, nbody, channel_flow and
    cp2k_density_matrix_trs4 all stopped agreeing with numpy.

    Two exact rewrites, both of which say what falling off the end already says:

    * a return in tail position, and anything after it in the same list, is dropped;
    * a guard that exits (``if c: <A>; return`` with ``<B>`` after it) becomes ``if c: <A> else:
      <B>``, which puts ``<A>`` and ``<B>`` back in tail position for the recursion.

    A return this cannot reach -- inside a loop, or under a guard that already carries an ``else``
    -- is left alone rather than guessed at.
    """
    kept: list[ast.stmt] = []
    for index, stmt in enumerate(body):
        if isinstance(stmt, ast.Return) and stmt.value is None:
            return kept
        rest = body[index + 1 :]
        guard_exits = isinstance(stmt, ast.If) and not stmt.orelse and exits_with_valueless_return(stmt.body)
        if isinstance(stmt, ast.If) and (not rest or guard_exits):
            trailing = rest or stmt.orelse
            arm = without_valueless_returns(stmt.body)
            stmt.body = arm or [ast.copy_location(ast.Pass(), stmt)]
            stmt.orelse = without_valueless_returns(trailing)
            kept.append(stmt)
            return kept
        kept.append(stmt)
    return kept


def render_program(
    kir: KernelIR,
    fn_name: str | None = None,
    helpers: Sequence[KernelIR] = (),
    nested: bool = False,
) -> RenderedProgram:
    """Lower ``kir``'s body into the form dace's frontend parses, and return it with its signature.

    Shared by the kernel and by every kept helper: a helper is a ``@dc.program`` of its own, so it
    needs the same desugaring, the same shape-read resolution and the same symbol promotion, and
    running it through a second code path would let the two drift.

    ``helpers`` is the whole kept-helper closure, not ``kir.helpers``: a helper calls a SIBLING and
    carries no list of its own. It is what :func:`materialize_strided_helper_args` reads to tell a
    call to one from any other call in the body.

    ``nested`` marks a kept helper, whose symbols dace SOLVES from the shapes its call site passes.
    The kernel program's own symbols are bound by recipe instead, so the two differ in what a
    declared extent may spell -- see :func:`with_named_floor_extents`.
    """
    if names_logical_sparse(kir):
        kir = lower(kir)
    kir = freeze_pinned_extent_scalars(kir)
    kir = freeze_shape_only_parameters(kir)
    name = fn_name or kir.kernel_name
    arrays = {a.name: a for a in kir.arrays}
    scalars = {s.name: s for s in kir.scalars}
    arr_shapes = {a.name: [str(s) for s in a.shape] for a in kir.arrays}
    symbol_names, shape_scalars = program_symbols(kir, arrays, scalars, arr_shapes)

    # A kept helper's parameter that its body seeds with a constant before anything reads it takes no argument: as a
    # data container it cannot be a slice step or an extent, as a local assigned a constant it is a symbol.
    seeded = constant_seeded_parameters(kir.tree) if nested else set()
    # Program signature: arrays + scalars in original input_args order; symbols are module-level.
    params: list[str] = []
    # A single-precision parameter of an opmath (machine-learning) helper is the compute dtype of a bf16 / fp8 argument,
    # not a deliberate float32: it follows the run precision.
    keep_single = not (nested and kir.opmath)
    for arg in kir.input_args:
        if arg in arrays:
            params.append(f"{arg}: {array_annotation(arrays[arg], keep_single)}")
        elif arg in scalars and arg not in shape_scalars and arg not in seeded:
            params.append(f"{arg}: {dace_dtype(scalars[arg].dtype)}")
        # symbols (and scalars promoted to symbols): skip (declared at module scope below)

    needs_complex = any(dace_dtype(a.dtype) == "dc_complex_float" for a in kir.arrays) or any(
        dace_dtype(s.dtype) == "dc_complex_float" for s in kir.scalars
    )

    # Desugar the body with the same pass numba uses for feature parity; falls back to verbatim on parse failure.
    fn_ast = desugared_function(kir)
    if kir.opmath:
        fn_ast = FoldLiteralMath().visit(PrecisionAllocations().visit(fn_ast))
    # Rewrite leaked np_float/np_complex tokens to the dace precision global the module binds.
    framework_dtype = RewriteFrameworkDtype()
    fn_ast = framework_dtype.visit(fn_ast)
    # ``np.asarray`` has no dace replacement; on an array it is numpy's own identity, so it goes.
    fn_ast = DropIdentityAsarray(rank_table(fn_ast, {a.name: len(a.shape) for a in kir.arrays})).visit(fn_ast)
    # dace's frontend has no conditional expression (RHS or nested value): lower both to if/else.
    # Array branches of different dtype kinds bind one name, so both take numpy's join first.
    declared_kinds = {a.name: kind for a in kir.arrays if (kind := kind_of_dtype_str(a.dtype)) is not None}
    ternary_ranks = rank_table(fn_ast, {a.name: len(a.shape) for a in kir.arrays})
    fn_ast = DesugarTernary(dtype_table_(fn_ast, declared_kinds), ternary_ranks).visit(fn_ast)
    # dace's frontend takes one comparator per Compare: split a chained range test into its links.
    fn_ast = DesugarChainedCompare().visit(fn_ast)
    # dace names a method call by its receiver chain: a call/subscript receiver is refused outright.
    fn_ast = BindMethodReceiver().visit(fn_ast)
    # One variable per loop NAME in dace, so nested loops sharing one -- two ``for _ in range(...)``
    # -- share a counter and the outer never ends. Before every pass below that reads a loop target.
    uniquify_nested_loop_targets(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # numpy infers a reshape's -1 from the size; dace takes the shape literally, so spell it out.
    fn_ast = ResolveInferredReshape(arr_shapes).visit(fn_ast)
    # dace unwraps a reshape's varargs then iterates them; a lone -1 is numpy's ravel.
    fn_ast = NormalizeReshape().visit(fn_ast)
    # dace refuses a store through a reshape it had to materialize; spell the copy numpy makes.
    fn_ast = MaterializeWrittenReshape().visit(fn_ast)
    # dace has no np.outer and rejects negative-stride subscripts; rewrite both to forms dace accepts.
    fn_ast = DesugarUnreplacedCalls({a.name: len(a.shape) for a in kir.arrays}).visit(fn_ast)
    # An einsum that contracts nothing is a broadcast product; dace's GEMM path mints a K=1 MatMul
    # whose views collapse to shapes its dispatch refuses. Say the product directly.
    fn_ast = DesugarContractionFreeEinsum().visit(fn_ast)
    fn_ast = DesugarReverseSlice().visit(fn_ast)
    # dace's frontend rejects element iteration over an array value: rewrite to an indexed range form.
    fn_ast = DesugarArrayIteration(
        lambda array: ast.parse(arr_shapes[array][0], mode="eval").body if arr_shapes.get(array) else None,
        lambda target, ordinal: f"__hpcagent_bench_idx{ordinal}",
    ).visit(fn_ast)
    # dace rejects a reversed dynamic-length slice (a View edge); snapshot it into a fixed-extent workspace first.
    arr_dtypes = {a.name: dace_dtype(a.dtype) for a in kir.arrays}
    fn_ast = MaterializeDynamicFlip(arr_shapes, arr_dtypes, set(symbol_names)).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # dace cannot codegen a chained assignment: one binding per target, the value evaluated once.
    chain_ranks = {**{a.name: len(a.shape) for a in kir.arrays}, **dict.fromkeys([*scalars, *symbol_names], 0)}
    fn_ast = dace_chained_assign_split(chain_ranks).visit(fn_ast)
    fn_ast = DropRedundantSliceStore().visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # dace does not lower a point-wise fancy-index WRITE; it answers garbage rather than refusing.
    scatter_ranks = rank_table(fn_ast, {a.name: len(a.shape) for a in kir.arrays})
    scatter_ranks.update(loop_target_ranks(fn_ast))
    fn_ast = PointwiseScatterToLoop(scatter_ranks).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # Turn __hpcagent_bench_zeros__() markers into np.zeros/np.ones with the declared initial value.
    zeros_locals = kir.zeros_locals
    zeros_fills = kir.zeros_fills
    local_dtypes = kir.local_dtypes
    default_dtype = kir.float_precision or "float64"
    resolve_zeros = ResolveZeros(zeros_locals, zeros_fills, local_dtypes, default_dtype)
    fn_ast = resolve_zeros.visit(fn_ast)
    declare_unallocated_zeros_locals(
        fn_ast, zeros_locals, resolve_zeros.allocated, zeros_fills, local_dtypes, default_dtype, set(kir.input_args)
    )
    # np.empty's dace replacement has no dtype default (unlike zeros/ones/full): a bare call means
    # numpy's own float64 default, so fill in the precision-driven float global explicitly.
    fn_ast = AnnotateEmptyDtype(dace_dtype(default_dtype)).visit(fn_ast)
    # A builtin used as a dtype reaches dace's descriptor as a str, which its dtype property rejects.
    fn_ast = RewriteBuiltinDtype(dace_dtype(default_dtype)).visit(fn_ast)
    # A promoted return is a PARAMETER here; re-allocating it in the body would leave it unwritten.
    out_params = {a: [t.replace(" ", "") for t in arr_shapes[a]] for a in kir.input_args if a in arrays}
    fn_ast = FillOutputParamRealloc(out_params).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # dace has no runtime .shape: rewrite arr.shape[k] to the symbolic dim and drop redundant/illegal symbol recomputes.
    # Tuple assignment first, so the shape passes below see the subscript spelling they resolve.
    fn_ast = SplitTupleAssign().visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # Before every .shape pass: what dace has no replacement for becomes a callback, and the
    # lowerings below spell their extents as .shape reads for those passes to resolve like any other.
    declared_ranks = {nm: len(dims) for nm, dims in arr_shapes.items()}
    complex_arrays = {nm for nm, dt in arr_dtypes.items() if "complex" in dt}
    fn_ast = LowerCallsDaceCannotReplace(rank_table(fn_ast, declared_ranks), complex_arrays).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    fn_ast = ShapeToSymbol(arr_shapes).visit(fn_ast)
    # ... and every remaining .shape read, including on a transient: one unresolved read makes the
    # enclosing size expression non-symbolic, and promotion is all-or-nothing.
    # A declared scalar or size symbol is rank 0 -- it broadcasts against anything and decides no
    # extent -- so it has to be KNOWN, because one unknown operand poisons the whole expression.
    value_shapes = {**arr_shapes, **{nm: [] for nm in list(scalars) + symbol_names}}
    fn_ast = ResolveShapeReads(value_shapes).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # dace sizes np.where from its branches: give a two-scalar where the condition's shape, or it refuses.
    fn_ast = BroadcastScalarWhere(value_shapes, "dc_float" if kir.opmath else None).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # Inline a shape scalar that's a pure symbolic alias of an existing dc.symbol, rather than promoting a fresh one.
    # Induction variables count as symbols here and NOWHERE else: they are atoms the inliner may fold
    # through, but promoting one to a dc.symbol the caller binds would fix it at one iteration.
    loop_syms = set(loop_induction_symbols(fn_ast))
    # Before the inliner runs, not after: an identity int() cast makes an alias unrecognisable, and
    # the whole point of the inliner is that one quantity keeps one spelling (warpx_field_gather's
    # ``o = int(depos_order)``). Every dc.symbol is minted int64 and is_symbol_expr admits only
    # integer-valued forms, so the cast of one computes nothing.
    integer_syms = set(symbol_names) | loop_syms
    fn_ast = StripIntegerCasts(lambda arg: is_symbol_expr(arg, integer_syms)).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # Before any inlining: the length name this reads has to still be standing.
    spell_aranges_with_named_lengths(fn_ast, set(arrays) | set(scalars) | set(symbol_names))
    fn_ast = inline_symbol_aliases(
        fn_ast, set(symbol_names) | loop_syms, set(arrays) | set(scalars) | set(symbol_names)
    )
    # Inline a transient's own .shape read used to size an accumulator (dace forbids name-as-both).
    fn_ast = inline_transient_shape_scalars(fn_ast, set(arrays) | set(scalars) | set(symbol_names))
    # Name any compound shape expression first, so promotion has a single name to work on.
    fn_ast = hoist_compound_extents(fn_ast, set(arrays) | set(scalars) | set(symbol_names))
    # Again over the names promotion is ABOUT to mint, to a FIXED POINT: each inlined helper
    # recopies the previous layer's extents, and inlining one SPLICES its definition into the shape
    # arguments, exposing names that were in no shape before (resnet's ``__inl1_kh = 7``).
    known = set(arrays) | set(scalars) | set(symbol_names)
    fn_ast = inline_exposed_aliases(fn_ast, known, set(symbol_names), loop_syms)
    # AFTER the alias inliner: the tap-loop span reaches here as the name ``span_h``, and only the
    # inlining above turns it into the ``A * stride + 1`` this matches on.
    # Integer scalar PARAMETERS count as symbols here: dace promotes each to its own ``__sym_x``
    # the moment a slice bound reads it, so a span built from one is a symbolic expression whether
    # or not this emitter calls it a symbol. Leaving ``stride`` out left ``span_h = (oh - 1) *
    # stride + 1`` un-spliced, and dace then compared ``ceiling(__sym_span_h/__sym_stride)``
    # against ``oh`` with no way to cancel the two minted names.
    int_scalars = {n for n, d in scalars.items() if d.dtype.startswith(("int", "uint"))}
    fn_ast = inline_slice_only_extents(fn_ast, set(symbol_names) | loop_syms | int_scalars, known)
    fn_ast = DivisibleStridedSpan().visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # dace forbids a data-dependent array shape; promote body-computed size scalars to dc.symbols the caller binds.
    promoted, symbol_defs, reassigned = plan_size_promotion(
        fn_ast, set(arrays) | set(scalars) | set(symbol_names), set(symbol_names)
    )
    for nm in promoted:
        if nm not in symbol_names:
            symbol_names.append(nm)
    if reassigned:
        fn_ast = SplitReassignedSize(reassigned).visit(fn_ast)
        ast.fix_missing_locations(fn_ast)
        # Seeded from the recipe, not the symbol: a symbol read only here is an ABI slot the caller must fill.
        recipes = dict(symbol_defs)
        fn_ast.body[0:0] = [ast.parse(f"{nm}_iter = {recipes[nm]}").body[0] for nm in reassigned]
    fn_ast = DropSymbolAssign(symbol_names).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # Last, after promotion: a name that became a dc.symbol is no longer a container, and neither
    # rewrite has anything to say about one. See dace issues 05 and 06 for both causes.
    declared_floats = {
        d.name for d in descs(kir.arrays, kir.scalars) if not d.dtype.startswith(("int", "uint", "bool"))
    }
    floats = float_names(fn_ast, declared_floats)
    fn_ast = CopyScalarAlias(value_shapes, floats, set(symbol_names) | set(scalars)).visit(fn_ast)
    widen_int_seeds(fn_ast, floats, set(symbol_names))
    ast.fix_missing_locations(fn_ast)
    # After every pass that emits ``t op= v`` and the size planners that read it as a mutation;
    # before the view passes, which must see the store it is.
    aug_seed = {**chain_ranks, **dict.fromkeys(symbol_names, 0), **loop_target_ranks(fn_ast)}
    fn_ast = DesugarAugAssign(settled_ranks(fn_ast, rank_table(fn_ast, aug_seed))).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    # Last, over the settled body: dace makes a View node per binding and refuses to reassign one.
    # A rebound view name gets a fresh name per binding where the live ranges are disjoint, and a
    # copy where they are not -- a merge or a loop needs a phi, which a rename is not. One
    # descriptor also cannot hold two shapes, so a re-allocation gets its own name too.
    symbol_set = frozenset(symbol_names)
    copy_view_bindings(fn_ast, mixed_view_names(fn_ast, symbol_set), symbol_set)
    copy_view_bindings(fn_ast, set(version_rebound_views(fn_ast, symbol_set)), symbol_set)
    copy_view_bindings(fn_ast, views_of_written_bases(fn_ast), symbol_set)
    version_reallocations(fn_ast)
    # Widest last: a name bound to a computed value in two arms of a branch is one descriptor dace
    # refuses to rebind, and the narrower predicates above see neither binding. Only the bindings
    # with disjoint live ranges are renamed -- a phi is declined, not invented.
    version_rebound_names(fn_ast, value_binding)
    ast.fix_missing_locations(fn_ast)
    body = without_valueless_returns(without_docstring(list(fn_ast.body)))
    # After the docstring, so the allocations do not displace it, and after every pass above, so
    # the argument expressions they rewrite have settled.
    if helpers:
        body = materialized_helper_args(kir, helpers, body, arr_shapes, symbol_names, default_dtype)
    # A kept helper's out-param: redeclare it with the extent its OWN body allocates, so the
    # closing ``hret[:] = out`` compares one expression with itself. See body_allocated_shape.
    hret = kir.return_kind if kir.return_kind in arrays else ""
    if hret:
        params, body, symbol_names = redeclared_helper_return(
            ProgramParts(name, params, body, symbol_names), arrays, set(scalars), hret, nested, keep_single
        )
    if kir.return_kind or reassigned:
        # A HELPER's symbol the settled program never names -- retired by the redeclaration above,
        # or cancelled out of an extent by extent_without_dead_symbols -- is not a symbol dace can
        # solve OR accept: passing a keyword the callee does not take is a DaceSyntaxError. A
        # reassigned size seeded from its recipe retires its own symbol the same way.
        prunable = set(symbol_names) if kir.return_kind else set(reassigned)
        symbol_names, symbol_defs = retired_unused_symbols(params, body, symbol_names, symbol_defs, prunable)
    params, body, symbol_names, symbol_defs, renames = renamed_sympy_reserved(params, body, symbol_names, symbol_defs)
    symbol_names, symbol_defs, pinned = without_pinned_symbols(kir, params, body, symbol_names, symbol_defs)

    return RenderedProgram(
        name=name,
        params=params,
        body=body,
        symbol_names=symbol_names,
        symbol_defs=symbol_defs,
        renames=renames,
        pinned=pinned,
        needs_complex=needs_complex or framework_dtype.used_complex,
    )


def constant_seeded_parameters(tree: ast.FunctionDef) -> set[str]:
    """The parameters ``tree`` starts by assigning a constant (``stride = 2``, the seed of a parameter its body
    rebinds): the argument is never read."""
    parameters = {a.arg for a in tree.args.args}
    seeded: set[str] = set()
    for stmt in without_docstring(list(tree.body)):
        if not (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Constant)
            and all(isinstance(t, ast.Name) for t in stmt.targets)
        ):
            break
        seeded.update(t.id for t in stmt.targets if isinstance(t, ast.Name) and t.id in parameters)
    return seeded


def program_symbols(
    kir: KernelIR, arrays: dict[str, ArrayDesc], scalars: dict[str, ScalarDesc], arr_shapes: dict[str, list[str]]
) -> tuple[list[str], OrderedSet[str]]:
    """``(dc.symbol names, scalar params promoted to symbols)`` of a program.

    Sparse kirs carry size symbols only in array shapes, so every free identifier of a declared
    shape is declared as a dc.symbol too.
    """
    symbol_names = [s.name for s in kir.symbols]
    known = set(arrays) | set(scalars)
    shape_idents: set[str] = set()
    for toks in arr_shapes.values():
        for tok in toks:
            for ident in IDENT_RE.findall(tok):
                shape_idents.add(ident)
                if ident not in known and ident not in symbol_names:
                    symbol_names.append(ident)
    # A scalar param used as an array shape (e.g. ``Nt`` sizing ``KE[Nt + 1]``) must be a dc.symbol:
    # a dace shape annotation cannot reference a runtime scalar, and a name cannot be both. Promote it
    # to a module-level symbol and drop it from the scalar params below (the caller binds it as a symbol).
    # Ordered: the loop below appends into ``symbol_names``, which IS the emitted dc.symbol
    # declaration block, so these have to keep the parameter order ``scalars`` came in.
    # A scalar used ONLY as a body extent -- lenet's ``C_before_fc1`` in
    # ``np.reshape(x, (N, C_before_fc1))`` -- appears in no declared array shape, so the scan above
    # never sees it and it stays a runtime scalar. DaCe cannot take a data descriptor as an extent:
    # the frontend tries to mint a symbol of that name and collides with the descriptor already
    # bound to it. Normalized on a COPY so both reshape spellings reach ``shape_argument`` in the
    # one form it reads. A rebound name is excluded -- a dc.symbol is immutable, and a name cannot
    # be both symbol and data.
    body_shape_idents = body_extent_names(kir.tree)
    shape_scalars = OrderedSet(s for s in scalars if s in shape_idents or s in body_shape_idents)
    for s in shape_scalars:
        if s not in symbol_names:
            symbol_names.append(s)

    return symbol_names, shape_scalars


def body_extent_names(tree: ast.FunctionDef) -> set[str]:
    """The names the body's shape arguments read, bar a rebound one. Normalized on a COPY so both
    reshape spellings reach ``shape_argument`` in the one form it reads."""
    body_probe = NormalizeReshape().visit(copy.deepcopy(tree))
    rebound = {n.id for n in walk_nodes(body_probe) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    rebound |= {
        n.value.id
        for n in walk_nodes(body_probe)
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)
    }
    names: set[str] = set()
    for node in walk_nodes(body_probe):
        shape_arg = shape_argument(node)
        if shape_arg is None:
            continue
        elements = shape_arg.elts if isinstance(shape_arg, (ast.Tuple, ast.List)) else [shape_arg]
        for element in elements:
            names |= {sub.id for sub in walk_nodes(element) if isinstance(sub, ast.Name) and sub.id not in rebound}
    return names


def desugared_function(kir: KernelIR) -> ast.FunctionDef:
    """The body desugared with the same pass numba uses for feature parity. A body the pass
    cannot desugar raises naming the kernel."""
    fn_ast = copy.deepcopy(kir.tree)
    fn_ast.name = kir.kernel_name
    try:
        desugared = desugar_for_python_backend(ast.unparse(fn_ast), kir, backend="dace")
    except Exception as error:  # noqa: BLE001 -- re-raised naming the kernel
        raise ValueError(
            f"dace desugar of {kir.kernel_name} ({kir.source_path}) failed: {type(error).__name__}: {error}"
        ) from error
    return next(n for n in ast.parse(desugared).body if isinstance(n, ast.FunctionDef))


def inline_exposed_aliases(
    fn_ast: ast.FunctionDef, known: set[str], symbols: set[str], loop_syms: set[str]
) -> ast.FunctionDef:
    """Inline symbol aliases over the names promotion is ABOUT to mint, to a FIXED POINT: each
    inlined helper recopies the previous layer's extents, and inlining one SPLICES its definition
    into the shape arguments, exposing names that were in no shape before."""
    previous: set[str] = set()
    for unused_round in range(INLINE_ALIAS_ROUNDS):
        promotable, unused_names, unused_mints = plan_size_promotion(fn_ast, known, symbols)
        if set(promotable) == previous:
            break  # nothing new was exposed: another round would substitute the same names again
        previous = set(promotable)
        fn_ast = inline_symbol_aliases(fn_ast, symbols | set(promotable) | loop_syms, known)
    return fn_ast


def without_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    """``body`` without a leading docstring."""
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def materialized_helper_args(
    kir: KernelIR,
    helpers: Sequence[KernelIR],
    body: Sequence[ast.stmt],
    arr_shapes: dict[str, list[str]],
    symbol_names: list[str],
    default_dtype: str,
) -> list[ast.stmt]:
    """``body`` with each strided argument of a kept-helper call materialized (see
    :func:`materialize_strided_helper_args`)."""
    written_by = {
        h.kernel_name: [any(a.name == p and a.is_output for a in h.arrays) for p in h.abi_param_order()]
        for h in helpers
    }
    local_shapes = {nm: list(dims) for nm, dims in kir.zeros_locals.items()}
    slice_dtypes = {a.name: a.dtype for a in kir.arrays}
    slice_dtypes.update({nm: kir.local_dtypes.get(nm, default_dtype) for nm in local_shapes})
    names = {a.name for a in kir.arrays} | {s.name for s in kir.scalars} | set(symbol_names)
    return materialize_strided_helper_args(
        body,
        written_by,
        {**arr_shapes, **local_shapes},
        slice_dtypes,
        names | set(kir.pinned_consts) | set(kir.inlined_consts),
    )


class ProgramParts(NamedTuple):
    """The parts of an emitted DaCe program: its name, parameters, body and size symbols."""

    name: str
    params: list[str]
    body: list[ast.stmt]
    symbol_names: list[str]


def redeclared_helper_return(
    parts: ProgramParts,
    arrays: dict[str, ArrayDesc],
    scalar_names: set[str],
    hret: str,
    nested: bool,
    keep_single: bool,
) -> tuple[list[str], list[ast.stmt], list[str]]:
    """``(params, body, symbol_names)`` with the helper's out-param ``hret`` redeclared with the
    extent its own body allocates, when every name of that extent resolves."""
    name, params, body, symbol_names = parts
    resolvable = set(arrays) | scalar_names | set(symbol_names)
    allocated = body_allocated_shape(body, hret, scalar_names | set(symbol_names))
    if not (allocated and all(i in resolvable for d in allocated for i in IDENT_RE.findall(d))):
        return params, body, symbol_names
    if nested:
        # Only a NESTED program: the kernel's own symbols are bound by recipe from the
        # harness (``symbol_defs``), and a name minted here would have none.
        allocated, body, symbol_names = with_named_floor_extents(
            name, allocated, body, symbol_names, resolvable | set(body_store_names(body))
        )
    rebuilt = array_annotation(dataclasses.replace(arrays[hret], shape=tuple(allocated)), keep_single)
    params = [f"{hret}: {rebuilt}" if p.split(":", 1)[0].strip() == hret else p for p in params]
    return params, body, symbol_names


def retired_unused_symbols(
    params: list[str],
    body: list[ast.stmt],
    symbol_names: list[str],
    symbol_defs: list[tuple[str, str]],
    prunable: set[str],
) -> tuple[list[str], list[tuple[str, str]]]:
    """``(symbol_names, symbol_defs)`` without the prunable symbols the settled program never names;
    a kept recipe reads its operands, so they stay bound."""
    used = {i for param in params for i in IDENT_RE.findall(param.split(":", 1)[1])}
    used |= {n.id for n in walk_nodes(ast.Module(body=body, type_ignores=[])) if isinstance(n, ast.Name)}
    while True:
        kept = {n for n, unused in symbol_defs if n in used or n not in prunable}
        reached = {i for n, e in symbol_defs if n in kept for i in IDENT_RE.findall(e)} - used
        if not reached:
            break
        used |= reached
    symbol_names = [s for s in symbol_names if s in used or s not in prunable]
    symbol_defs = [(n, e) for n, e in symbol_defs if n in used or n not in prunable]
    return symbol_names, symbol_defs


def renamed_sympy_reserved(
    params: list[str], body: list[ast.stmt], symbol_names: list[str], symbol_defs: list[tuple[str, str]]
) -> tuple[list[str], list[ast.stmt], list[str], list[tuple[str, str]], dict[str, str]]:
    """Rename every bound name that collides with a sympy callable (not a variable to dace, see
    sympy_reserved) and return the map with the renamed parts: the emitted program is the only
    place the new spelling exists, so the caller rewrites its keyword arguments to match."""
    param_names = [p.split(":", 1)[0].strip() for p in params]
    candidates = OrderedSet([*param_names, *symbol_names, *body_store_names(body)])
    renames = {n: f"__{n}" for n in candidates if sympy_reserved(n)}
    if renames:
        body = [RenameNames(renames).visit(stmt) for stmt in body]
        params = [
            f"{renames.get(n, n)}: {p.split(':', 1)[1].strip()}" for n, p in zip(param_names, params, strict=False)
        ]
        symbol_names = [renames.get(n, n) for n in symbol_names]
        # The recipe is evaluated by the CALLER over the renamed keyword arguments, so its free
        # names have to be renamed with them or the eval below raises NameError on the old spelling.
        symbol_defs = [
            (renames.get(n, n), ast.unparse(RenameNames(renames).visit(ast.parse(e, mode="eval")).body))
            for n, e in symbol_defs
        ]
    return params, body, symbol_names, symbol_defs, renames


def without_pinned_symbols(
    kir: KernelIR,
    params: list[str],
    body: Sequence[ast.stmt],
    symbol_names: list[str],
    symbol_defs: list[tuple[str, str]],
) -> tuple[list[str], list[tuple[str, str]], dict[str, PinnedValue]]:
    """``(symbol_names, symbol_defs, pinned)``: a PINNED CONFIG knob is a constant, not a symbol.

    The C leg spells it ``constexpr int64_t max_iter = 100``, and lowering having promoted it (it
    sizes a workspace) must not turn it into a dc.symbol: nothing binds such a symbol --
    ``bind_free_symbols`` recovers a symbol from an array's shape or from a recipe, and a config
    knob is neither. Substituted into the recipes too, because the CALLER evaluates those outside
    this module, where the name does not exist. Only the knobs the program names are kept, and the
    SIGNATURE counts as a use: a knob may size a parameter and appear nowhere in the body.
    """
    pinned = {n: v for n, v in (kir.pinned_consts or {}).items() if n in symbol_names}
    if not pinned:
        return symbol_names, symbol_defs, pinned
    symbol_names = [n for n in symbol_names if n not in pinned]
    literals: dict[str, ast.expr] = {n: ast.Constant(value=v) for n, v in pinned.items()}
    symbol_defs = [
        (n, ast.unparse(SubstituteLoads(literals).visit(ast.parse(e, mode="eval")).body)) for n, e in symbol_defs
    ]
    named = {node.id for stmt in body for node in walk_nodes(stmt) if isinstance(node, ast.Name)}
    named |= {ident for param in params for ident in IDENT_RE.findall(param)}
    return symbol_names, symbol_defs, {n: v for n, v in pinned.items() if n in named}


def folded_with_constants(text: str, pinned: dict[str, PinnedValue]) -> str:
    """``text`` with every pinned knob replaced by its value, then folded.

    One canonical form for both sides of a lookup. ``c_out_per_group = out_channels //
    conv_transpose_groups`` and a ``bias`` declared ``out_channels`` long are the same extent
    whenever the knob is 1, and only substituting the knob makes the two texts say so.

    Through sympy, not the syntactic folder: the two spellings of one extent differ by arithmetic
    the identities do not reach -- ``1 * (kernel_size - 1) + output_padding + 1`` against
    ``kernel_size + output_padding`` -- and a key that is not canonical answers for nothing. The
    result is never emitted, only compared, so ``floor`` appearing in it costs nothing.
    """
    substituted = IDENT_RE.sub(lambda m: str(pinned[m.group()]) if m.group() in pinned else m.group(), text)
    canonical = sympify_shape(substituted)
    return str(canonical) if canonical is not None else fold_shape_expr(substituted)


def caller_side_recipe(owner: ast.FunctionDef, arg: ast.expr, pinned: dict[str, PinnedValue]) -> str:
    """The folded expression a call ARGUMENT stands for, or ``""`` when there is not one.

    An expression argument is its own recipe; a bare Name is one only through the owner's single
    assignment to it. Anything bound more than once has no one recipe and is declined.
    """
    if not isinstance(arg, ast.Name):
        return folded_with_constants(ast.unparse(arg), pinned)
    bound = [
        st.value
        for st in walk_nodes(owner)
        if isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
        and st.targets[0].id == arg.id
    ]
    if bound:
        return folded_with_constants(ast.unparse(bound[0]), pinned) if len(bound) == 1 else ""
    # A name the owner never assigns has no recipe: it IS the caller's symbol, and which of the two
    # spellings survives is the ALIAS pass's call, made with the captured names in hand. Answering
    # here as well put BOTH directions in one map -- ``channels -> c`` from the alias pass beside
    # ``c -> channels`` from this one -- and with_helper_vocabulary then moved the two sides apart,
    # respelling the descriptors caller->helper while RenameNames took the body helper->caller:
    # max_pooling_2d declared [batch_size, c, h, w] over a body computing in channels/height/width.
    return ""
