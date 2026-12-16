# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The lowering pipeline: :class:`LoweringContext`, the ordered phases, and :func:`lower`."""

import ast
import copy
import re
from collections.abc import Callable, Sequence
from typing import Any

from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_common import dtypes
from hpcagent_bench.translators.numpyto_common.ast_build import walk_nodes
from hpcagent_bench.translators.numpyto_common.frontend import (
    collect_inlined_scalar_defs,
    resolve_shape_attr_tokens,
    substitute_inlined_scalar_defs,
)
from hpcagent_bench.translators.numpyto_common.ir import KernelIR, descs, stamp_symbol_assumptions
from hpcagent_bench.translators.numpyto_common.lib_nodes.array_methods import ArrayMethodRewriter
from hpcagent_bench.translators.numpyto_common.lib_nodes.blas import BLAS_GEMM_MARKER, BLAS_GEMM_STRIDED_MARKER
from hpcagent_bench.translators.numpyto_common.lib_nodes.dims import DIM_IDENT_RE
from hpcagent_bench.translators.numpyto_common.lib_nodes.fft import FFT_LIBRARY_MARKER, FFTN_LIBRARY_MARKER
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import const_or_name
from hpcagent_bench.translators.numpyto_common.lib_nodes.linalg import reset_temp_counters
from hpcagent_bench.translators.numpyto_common.lib_nodes.rewriter import LibNodeRewriter
from hpcagent_bench.translators.numpyto_common.limits import FIXPOINT_ROUNDS, SHALLOW_ROUNDS
from hpcagent_bench.translators.numpyto_common.lowering.calls import (
    AstypeRewriter,
    ConditionalNoneAllocRewriter,
    EnumerateZipRewriter,
    MatmulCallRewriter,
    NpAliasRewriter,
    ReshapeMethodRewriter,
    ScalarTimesMatmulRewriter,
    TransposeRewriter,
)
from hpcagent_bench.translators.numpyto_common.lowering.casts import (
    BuiltinCastRewriter,
    ScalarFloatTagger,
    TrueDivisionPromoter,
)
from hpcagent_bench.translators.numpyto_common.lowering.chains import ChainedSubscriptFlattener
from hpcagent_bench.translators.numpyto_common.lowering.complex import (
    REAL_FOR_COMPLEX,
    PromoteMixedComplexIfExp,
    RealConjDropper,
    seed_complex_work_dtypes,
    walk_complex,
)
from hpcagent_bench.translators.numpyto_common.lowering.constructors import (
    CopyToAllocAndFill,
    EyeCallHoister,
    EyeToZerosDiagonal,
    FullCallHoister,
    FullLikeRewriter,
    MgridLowering,
    ZerosRewriter,
)
from hpcagent_bench.translators.numpyto_common.lowering.contraction import contract_elementwise_temporaries
from hpcagent_bench.translators.numpyto_common.lowering.forward_subst import (
    ForwardSubstituteInvariantScalars,
    SelfAssignDropper,
)
from hpcagent_bench.translators.numpyto_common.lowering.hoisting import ComputedIndexCallHoister, MethodCallRewriter
from hpcagent_bench.translators.numpyto_common.lowering.loop_fusion import LoopFusion
from hpcagent_bench.translators.numpyto_common.lowering.masks import (
    BooleanMaskReductionRewriter,
    BooleanMaskRewriter,
    collect_bool_names,
)
from hpcagent_bench.translators.numpyto_common.lowering.mathfuncs import MathRewriter
from hpcagent_bench.translators.numpyto_common.lowering.nest_fusion import NestFusion
from hpcagent_bench.translators.numpyto_common.lowering.nonzero_rows import NonzeroRowsToGuardedLoop
from hpcagent_bench.translators.numpyto_common.lowering.scatter import ScatterAtRewriter
from hpcagent_bench.translators.numpyto_common.lowering.shape_harvest import collect_dim_aliases, harvest_local_shapes
from hpcagent_bench.translators.numpyto_common.lowering.shape_reads import (
    ResolveArrShape,
    ShapeMidExpressionRewriter,
    fold_shape_reads_in_table,
)
from hpcagent_bench.translators.numpyto_common.lowering.signature import (
    detect_output_and_index_arrays,
    fold_shape_aliases,
    promote_free_names_to_params,
    promote_shape_symbols_to_params,
    refuse_real_result_used_as_integer,
    refuse_unbindable_argument_dtypes,
    retype_helper_temporaries,
    retype_int_helper_scalars,
)
from hpcagent_bench.translators.numpyto_common.lowering.slice_fusion import LiftFreshArrayFromSlices, SliceFusion
from hpcagent_bench.translators.numpyto_common.lowering.ssa import ssa_rename_reassigned
from hpcagent_bench.translators.numpyto_common.lowering.sugar import (
    MembershipToComparisons,
    UnrollConstRangeComprehension,
)
from hpcagent_bench.translators.numpyto_common.lowering.tuples import (
    ShapeTableTupleSplit,
    TupleLocalPropagator,
    TupleSubscriptFolder,
)
from hpcagent_bench.translators.numpyto_common.lowering.views import (
    EllipsisExpander,
    PadImplicitTrailingSlices,
    fold_slice_view_aliases,
    fold_subarray_aliases,
    write_back_views,
)
from hpcagent_bench.translators.numpyto_common.lowering.whole_array import WholeArrayAssignRewriter
from hpcagent_bench.translators.numpyto_common.statement_desugar import DesugarArrayIteration, SplitChainedAssign

__all__ = [
    "INL_RE",
    "LOWER_PHASES",
    "LoweringContext",
    "dtype_verdict",
    "elementwise_store",
    "fix_real_scalar_dtypes",
    "fold_local_shape_attr_tokens",
    "kernel_float_dtype",
    "lower",
    "lp_contract_elementwise_temporaries",
    "lp_forward_substitute_invariant_scalars",
    "lp_libnode_expand",
    "lp_loop_fusion",
    "lp_lower_helpers",
    "lp_normalize_calls",
    "lp_normalize_index_access",
    "lp_pre_libnode_normalize",
    "lp_promote_params",
    "lp_promote_true_division",
    "lp_resolve_inlined_shapes",
    "lp_scalarized_math_rename",
    "lp_scatter_at",
    "lp_seed_dtypes_and_harvest",
    "lp_seed_shape_table",
    "lp_slice_fusion_and_resolve",
    "lp_slice_normalize_and_lift",
    "lp_whole_array_and_zeros",
    "required",
    "scalar_return_helpers",
    "tag_complex_locals",
]

#: Matches a residual inlined-scalar token (``__inl3_N``) or an unresolved
#: ``arr.shape[`` attribute access -- the never-worse guard in the inl resolver
#: keeps the original token whenever expansion would leave one of these behind.
INL_RE = re.compile(r"__inl\w*|\w+\.shape\[")


class LoweringContext:
    """Mutable state threaded across ordered lowering phases; finalised side-tables are written
    straight onto typed :attr:`KernelIR` fields.
    """

    __slots__ = (
        "arrays_shapes",
        "blas",
        "blas_complex",
        "bool_names",
        "dim_aliases",
        "fft_library",
        "fft_library_nd",
        "inl_defs",
        "iter_rewriter",
        "kir",
        "lapack_library",
        "lib_rewriter",
        "lib_shape_table",
        "local_dtypes",
        "native_call",
        "original_kir",
        "param_seed",
        "resolve_inl_table",
        "scalar_temps",
        "shapes",
        "sibling_scalar_helpers",
        "sort_library",
        "tree",
        "wa_rewriter",
        "zeros",
        "zeros_locals",
    )

    def __init__(self, original_kir: KernelIR, lowered: KernelIR) -> None:
        #: The un-lowered input IR -- source of ``.sparse`` and ``.helpers``.
        self.original_kir = original_kir
        #: Target's "I render this numpy call myself" predicate; see :func:`lower`.
        self.native_call: (
            Callable[[tuple[str, str], ast.Call, dict[str, tuple[str, ...]], dict[str, str]], bool] | None
        ) = None
        #: Target renders a dense 2-D float GEMM as a BLAS call; see :func:`lower`.
        self.blas: bool = False
        #: The target's gemm also takes complex operands; see :func:`lower`.
        self.blas_complex: bool = False
        #: Target renders a whole-array 1-D np.fft.* as an FFT_LIBRARY_MARKER call; see :func:`lower`.
        self.fft_library: bool = False
        #: Target renders a batched / N-D np.fft.* as FFTN_LIBRARY_MARKER; see :func:`lower`.
        self.fft_library_nd: bool = False
        #: Target renders np.sort / np.argsort as SORT_LIBRARY_MARKER; see :func:`lower`.
        self.sort_library: bool = False
        #: Target renders np.linalg.solve as SOLVE_LIBRARY_MARKER (LAPACK ?gesv); see :func:`lower`.
        self.lapack_library: bool = False
        #: By-value scalar helpers this IR can call but does not itself list -- a HELPER body's
        #: own IR carries no helper list, so its siblings are handed down by :func:`lower`.
        self.sibling_scalar_helpers: set[str] = set()
        #: The working (lowered) IR -- what :func:`lower` returns.
        self.kir = lowered
        #: Shortcut to the function-body AST every pass rewrites in place.
        self.tree = lowered.tree
        #: Boolean-array names harvested here, before earlier lowering turns mask producers
        #: (``I = np.less(...)``) into explicit loops.
        self.bool_names: set[str] = collect_bool_names(lowered.tree, lowered.arrays)
        # Shape / dtype tables built up across phases and consumed downstream.
        self.arrays_shapes: dict[str, tuple[str, ...]] = {}
        self.lib_shape_table: dict[str, tuple[str, ...]] = {}
        self.local_dtypes: dict[str, str] = {}
        self.zeros_locals: dict[str, tuple[str, ...]] = {}
        self.shapes: dict[str, tuple[str, ...]] = {}
        self.scalar_temps: dict[str, tuple[str, ...]] = {}
        self.inl_defs: dict[str, str] = {}
        #: Dimension local -> its definition (``channels`` -> ``embed_dim``), for the matmul
        #: hoister's token comparison. See :func:`collect_dim_aliases`.
        self.dim_aliases: dict[str, str] = {}
        self.param_seed: dict[str, tuple[str, ...]] = {}
        #: Bound ``resolve_inl_table_`` closure, set in the resolve-inl phase and
        #: re-used by the slice-normalise phase (both resolve ``__inl`` tokens).
        self.resolve_inl_table: Callable[[dict[str, tuple[str, ...]]], None] | None = None
        # Rewriter handles whose post-visit state a later phase consumes.
        self.iter_rewriter: DesugarArrayIteration | None = None
        self.wa_rewriter: WholeArrayAssignRewriter | None = None
        self.lib_rewriter: LibNodeRewriter | None = None
        self.zeros: ZerosRewriter | None = None


def required[T](value: T | None, what: str) -> T:
    """``value``, which an earlier lowering phase must already have built."""
    if value is None:
        raise RuntimeError(f"lowering phase order: {what} is not built yet")
    return value


def signature_float_dtype(kir: KernelIR) -> str:
    """The kernel's compute float before run precision: storage-only ABI compute dtype; float32 when
    every real float in the signature is float32/float16; else float64 (matches gemm choice).
    """
    storage = {dtypes.compute_dtype(a.dtype) for a in kir.arrays if a.dtype and dtypes.is_storage_only(a.dtype)}
    if len(storage) == 1:
        return storage.pop()
    reals = {dtypes.c_type(dtypes.compute_dtype(d.dtype)) for d in descs(kir.arrays, kir.scalars) if d.dtype}
    reals &= {"_Float16", "float", "double"}
    return "float32" if reals and reals <= {"_Float16", "float"} else "float64"


def kernel_float_dtype(kir: KernelIR) -> str:
    """The float a kernel computes and types an untyped literal or temp in: the run precision, else its signature's."""
    return kir.float_precision or signature_float_dtype(kir)


def user_functions(ctx: LoweringContext) -> set[str]:
    """Names of the functions the kernel module defines: its emitted helpers and any def left in the tree."""
    names = {h.kernel_name for h in ctx.kir.helpers}
    names |= {n.name for n in walk_nodes(ctx.tree) if isinstance(n, ast.FunctionDef)}
    return names


def lp_seed_shape_table(ctx: LoweringContext) -> None:
    """Seed the array-shape table, then resolve shape-mid-expressions and ellipses (in that order so downstream passes see bare symbols)."""
    lowered = ctx.kir
    ctx.arrays_shapes = {a.name: tuple(a.shape) for a in lowered.arrays}
    # Sparse arrays are absent from ``lowered.arrays``, but the body still reads ``A.shape[i]``:
    # seed the shape table from each sparse desc's logical_shape.
    for sname, sd in (lowered.sparse or {}).items():
        if sd.logical_shape:
            ctx.arrays_shapes.setdefault(sname, tuple(sd.logical_shape))
    ShapeMidExpressionRewriter(ctx.arrays_shapes).visit(ctx.tree)
    # Index-access normalisation is deferred to ``normalize-index-access`` after harvest/inlined
    # shape resolution, so post-inline locals' ranks are known.


def lp_normalize_calls(ctx: LoweringContext) -> None:
    """Canonicalise numpy call / method forms (alloc, matmul, transpose, math,
    casts, iteration, tuple-unpack) into the loop-lowerable subset."""
    tree = ctx.tree
    ash = ctx.arrays_shapes
    NpAliasRewriter().visit(tree)
    # Before anything reads an operand LIST: a constant-range comprehension is the list, spelled
    # as a loop (np.concatenate's im2col taps), and no later pass can see through one.
    UnrollConstRangeComprehension().visit(tree)
    MembershipToComparisons().visit(tree)
    # Before any pass sizes a local: a data-dependent np.nonzero selection has no extent, its row loop does.
    seed_ranks = {name: len(shape) for name, shape in ash.items()}
    seed_ranks.update((desc.name, 0) for desc in descs(ctx.kir.scalars, ctx.kir.symbols))
    NonzeroRowsToGuardedLoop(tree, seed_ranks).run()
    # ``X = alloc(...) if cond else None`` -> ``X = alloc(...)`` before the zeros
    # harvester runs, so the conditionally-allocated buffer is seen as a plain local
    # (the backends have no ``None``; reads are guarded by the same ``cond``).
    ConditionalNoneAllocRewriter().visit(tree)
    # A nested ``np.full`` (the causal mask's ``np.triu(np.full(..., -inf), 1)``) is spilled
    # to a temp first, so the direct-assign rewriter below sees it.
    FullCallHoister().visit(tree)
    FullLikeRewriter().visit(tree)
    # ``np.eye``/``np.identity`` -> zeros + diagonal fill BEFORE zeros harvest; a nested
    # ``... + 1e-12 * np.eye(k)`` is spilled to a temp first.
    EyeCallHoister().visit(tree)
    EyeToZerosDiagonal().visit(tree)
    # Same reason, same place: a copy must DECLARE its buffer, not just share a shape token.
    CopyToAllocAndFill().visit(tree)
    MatmulCallRewriter().visit(tree)
    # ``np.<op>.at`` lowering runs later (``lp_scatter_at``), once the local temps it sizes
    # (from arange/reductions/einsum) are materialised.
    TransposeRewriter(set(ctx.original_kir.sparse or {})).visit(tree)
    # Local arrays too, not just declared parameters: fv3_dycore's y-stage reads
    # ``.astype(q_advected_x.dtype)`` off an intermediate, and an unresolved dtype drops the cast,
    # which leaves Fortran multiplying a REAL by the LOGICAL mask.
    AstypeRewriter(
        {
            **{k: v for k, v in ctx.local_dtypes.items() if v},
            **{a.name: a.dtype for a in ctx.kir.arrays if a.dtype},
        },
        default_float=next((a.dtype for a in ctx.kir.arrays if a.dtype and a.dtype.startswith("float")), ""),
    ).visit(tree)
    MethodCallRewriter().visit(tree)
    # A Call in subscript-index position (``v[np.argmax(np.abs(v))]``) is hoisted
    # to a fresh temp so the index is a bare Name the backends emit; the spilled
    # ``__ix = np.argmax(...)`` is expanded by the later LibNode reduction pass.
    ComputedIndexCallHoister().visit(tree)

    def leading_extent(array: str) -> ast.expr | None:
        shape = ash.get(array)
        return const_or_name(shape[0]) if shape else None

    ctx.iter_rewriter = DesugarArrayIteration(leading_extent, lambda target, ordinal: f"__ai{ordinal + 1}")
    ctx.iter_rewriter.visit(tree)
    EnumerateZipRewriter(leading_extent).visit(tree)
    BuiltinCastRewriter().visit(tree)
    # The LOCAL array shapes too, exactly as the two later MathRewriter sites do. With only
    # the declared arrays, an inlined helper's temps look like scalars, and np.maximum on two
    # of them took the scalar rename: __npb_fmax(double *, double *).
    MathRewriter(
        set(ash.keys()) | set(ctx.lib_shape_table.keys()), defer_array_capable=True, user_functions=user_functions(ctx)
    ).visit(tree)
    # ``a = b = v``: ``v`` once -- a temp for a scalar, one name for an array's one buffer.
    chain_ranks = {name: len(shape) for name, shape in ash.items()}
    chain_ranks.update((desc.name, 0) for desc in descs(ctx.kir.scalars, ctx.kir.symbols))
    SplitChainedAssign(lambda ordinal: f"__chain{ordinal}", seed_ranks=chain_ranks).visit(tree)
    tuple_rewriter = ShapeTableTupleSplit(ash)
    tuple_rewriter.visit(tree)
    # Stash the int-locals so the emitter can declare them.
    ctx.kir.int_locals = tuple_rewriter.int_locals
    # Last: delete the ``X = X`` statements the shape rewrites above leave behind, while
    # the arrays / shape tables that say which names must survive are still exact. Runs
    # before promote-params, which is indifferent to them either way.
    SelfAssignDropper(set(ctx.arrays_shapes) | set(ctx.kir.reassign_shapes)).visit(tree)


def lp_promote_params(ctx: LoweringContext) -> None:
    """Promote shape symbols/free names to params and flag output+index arrays after tuple-unpack
    expansion (e.g. ``n, k = a.shape`` then ``range(n)``).
    """
    lowered = ctx.kir
    fold_shape_aliases(lowered)
    promote_shape_symbols_to_params(lowered)
    # Anything still referenced in the body that isn't a declared parameter,
    # builtin, or assigned local becomes an ``int`` parameter (symbolic strides /
    # chunk sizes in TSVC-2.5 kernels).
    promote_free_names_to_params(lowered)
    # Body-driven: detect writes (is_output) and index-array usage (int64 dtype), including
    # writes through helper calls (:func:`written_through_helpers`).
    detect_output_and_index_arrays(lowered, ctx.original_kir.helpers)


def lp_pre_libnode_normalize(ctx: LoweringContext) -> None:
    """Pre-LibNode normalisation: mgrid, ``x.shape =`` reshape, tuple-subscript
    fold, boolean-mask reduction fusion. Also seeds the LibNode shape table."""
    tree = ctx.tree
    ctx.lib_shape_table = dict(ctx.arrays_shapes)
    # Pre-pass: collapse chained subscripts ``A[i][j]`` -> ``A[i, j]`` (vexx_k's
    # ``tabxx_qr[ia][:, ijtoh[ih, jh]]`` / ``becxx[:, jbnd, ikq][ikb]``) so the
    # harvest, scalarizers and fancy-scatter store all see a single-level access.
    ChainedSubscriptFlattener(ctx.arrays_shapes, bool_names=ctx.bool_names, explicit_trailing_axes=True).visit(tree)
    ast.fix_missing_locations(tree)
    # Pre-pass: lower ``Xi, Yi = np.mgrid[a:b, c:d]`` tuple-unpack assignments to a
    # pair of per-element init loops -- before the main harvest so the resulting
    # fresh arrays get their shape registered like any other local.
    MgridLowering().visit(tree)
    ast.fix_missing_locations(tree)
    # Forward-substitute a shape-tuple local (``shp = (Lb, ..., nstate)``) into its uses
    # BEFORE harvest so ``np.reshape(x, shp)`` is sized from the concrete tuple.
    TupleLocalPropagator().run(tree)
    ast.fix_missing_locations(tree)
    # Fold ``(a, b, c)[K]`` Tuple subscripts -- comes from ``arr.shape[-2]`` when
    # the shape is a tuple literal.
    TupleSubscriptFolder().visit(tree)
    ast.fix_missing_locations(tree)
    # Fuse ``tmp = arr[mask]; X = np.<reduction>(tmp)`` into one masked loop, avoiding the
    # dynamic-length compacted view; seeded with kernel-array shapes.
    BooleanMaskReductionRewriter(ctx.arrays_shapes, ctx.bool_names).visit(tree)
    ast.fix_missing_locations(tree)


def scalar_return_helpers(ctx: "LoweringContext") -> set[str]:
    """Names of the by-value SCALAR helpers reachable from the body being lowered."""
    own = {h.kernel_name for h in ctx.original_kir.helpers if h.return_kind == "scalar"}
    return own | ctx.sibling_scalar_helpers


def lp_seed_dtypes_and_harvest(ctx: LoweringContext) -> None:
    """Seed local dtypes (signature + boolean constructors), unify mixed-complex
    selects, SSA-rename reassigned locals, then harvest local-array shapes."""
    tree = ctx.tree
    # Seed with signature-array dtypes so downstream passes treat declared arrays like locals.
    ctx.local_dtypes = {}
    # Bind the finalised table onto the IR now; the phases below mutate it in
    # place, so the emitter reads the fully-populated dict after ``lower`` returns.
    ctx.kir.local_dtypes = ctx.local_dtypes
    for arr in ctx.kir.arrays:
        if arr.dtype:
            ctx.local_dtypes[arr.name] = arr.dtype
    # Seed boolean locals from explicit ``dtype=np.bool_`` constructors so derived masks are
    # declared bool/logical before whole-array rewriting.
    for s_ in walk_nodes(tree):
        if (
            isinstance(s_, ast.Assign)
            and len(s_.targets) == 1
            and isinstance(s_.targets[0], ast.Name)
            and isinstance(s_.value, ast.Call)
        ):
            for kw_ in s_.value.keywords:
                if kw_.arg != "dtype":
                    continue
                dv_ = kw_.value
                if (isinstance(dv_, ast.Attribute) and dv_.attr in ("bool_", "bool")) or (
                    isinstance(dv_, ast.Name) and dv_.id == "bool"
                ):
                    ctx.local_dtypes.setdefault(s_.targets[0].id, "bool_")
    # A local the mask harvest already PROVED boolean is declared boolean too. Left at the float
    # default, velocity_tendencies' ``lvl_active = levelmask[band] | levelmask[band_next]`` emitted
    # a bitwise-or on two doubles, which is not a C operation at all.
    for bool_name in ctx.bool_names:
        ctx.local_dtypes.setdefault(bool_name, "bool_")
    # Seed complex work-array temps and derived scalar reads (eigh cyclic-Jacobi) BEFORE
    # true-division and libnode-expand consume them (otherwise wrong float cast and dropped conj).
    seed_complex_work_dtypes(tree, ctx.local_dtypes, {a.name: a.dtype for a in ctx.kir.arrays})
    # SSA-style rename for locals reassigned with different broadcast extents; runs BEFORE
    # harvest so each version registers under its own name.
    ssa_rename_reassigned(tree, ctx.arrays_shapes)
    harvest_local_shapes(tree, ctx.lib_shape_table, ctx.local_dtypes, scalar_return_helpers(ctx))
    # Unify a mixed real/complex conditional's branches into a complex select for strict
    # Fortran merge/JIT unifiers; runs AFTER harvest so complex local branches are known.
    PromoteMixedComplexIfExp(ctx.local_dtypes).visit(tree)


def lp_resolve_inlined_shapes(ctx: LoweringContext) -> None:
    """Resolve inlined-scalar dim tokens in the harvest table, inherit loop-var
    dtypes, and pre-lift ``alpha * A`` so the matmul hoister sees a bare Name."""
    tree = ctx.tree
    # Inlined-helper locals (``__inl1_output``) get shape from ``__inl<k>_`` dim-locals assigned
    # LATER in the body, so fn-top sizing reads garbage. Substitute the dim-locals away
    # (fixpoint) and concretise ``param.shape[i]`` against real params for declaration/malloc.
    ctx.inl_defs = collect_inlined_scalar_defs(tree)
    ctx.param_seed = {n: tuple(s) for n, s in ctx.arrays_shapes.items()}
    ctx.dim_aliases = collect_dim_aliases(tree, set(ctx.arrays_shapes) | set(ctx.lib_shape_table))

    def resolve_inl(shape: tuple[str, ...]) -> tuple[str, ...]:
        """Substitute ``__inl<k>_`` dim-locals away then resolve ``param.shape[i]`` to a pure-param shape
        tuple. Never-worse: rewrite a token only when the result fully resolves to real parameters,
        else keep the original for the source-order pass.
        """
        if not ctx.inl_defs:
            return tuple(shape)
        subbed = substitute_inlined_scalar_defs(tuple(shape), ctx.inl_defs)
        resolved = resolve_shape_attr_tokens(subbed, ctx.param_seed)
        return tuple(new if not INL_RE.search(new) else str(orig) for orig, new in zip(shape, resolved, strict=False))

    def resolve_inl_table_(table: dict[str, tuple[str, ...]]) -> None:
        for nm in table:
            table[nm] = resolve_inl(table[nm])

    ctx.resolve_inl_table = resolve_inl_table_
    # Resolve the harvest table now so consumers (e.g. WholeArrayAssignRewriter deciding
    # broadcast vs raw pointer add) see ``__inl1_output``'s real shape; the never-worse guard
    # leaves chained-inline locals for the source-order resolver.
    if ctx.inl_defs:
        resolve_inl_table_(ctx.lib_shape_table)
    # Loop-var dtype inheritance: ``for b in data:`` (where ``data`` is
    # uint8) declares ``b`` as the element dtype of ``data``.
    array_dtypes_by_name = {a.name: a.dtype for a in ctx.kir.arrays}
    for loop_var, source_arr in required(ctx.iter_rewriter, "iter_rewriter").var_to_array.items():
        src_dt = array_dtypes_by_name.get(source_arr) or ctx.local_dtypes.get(source_arr)
        if src_dt is not None:
            ctx.local_dtypes[loop_var] = src_dt
    # Pre-matmul: lift ``alpha * A`` -> temp so the matmul hoister sees a bare Name
    # on the left of ``A @ B``. The pre-lift runs per Assign.
    ctx.scalar_temps = {}
    scalar_counter = [0]
    for stmt in list(tree.body):
        if isinstance(stmt, (ast.Assign, ast.AugAssign)):
            sm = ScalarTimesMatmulRewriter(ctx.lib_shape_table, ctx.scalar_temps, scalar_counter)
            stmt.value = sm.visit(stmt.value)
            # Prepend pre_stmts before the original statement.
            if sm.pre_stmts:
                idx = tree.body.index(stmt)
                tree.body[idx:idx] = sm.pre_stmts


def lp_normalize_index_access(ctx: LoweringContext) -> None:
    """Index-access normalisation run once after every array shape is known: flatten chained
    subscripts (:class:`ChainedSubscriptFlattener`), expand ``...`` (:class:`EllipsisExpander`),
    and pad implicit trailing full slices (:class:`PadImplicitTrailingSlices`). Reads shapes
    from :attr:`ctx.lib_shape_table` (declared arrays plus harvested/inlined locals).
    """
    tree = ctx.tree
    shapes = ctx.lib_shape_table
    ChainedSubscriptFlattener(shapes, bool_names=ctx.bool_names).visit(tree)
    EllipsisExpander(shapes).visit(tree)
    PadImplicitTrailingSlices(shapes).visit(tree)
    # Re-fold ``.shape`` reads now that post-inline local shapes are harvested (the seed-time
    # pass only knew declared arrays); must resolve before reshape/LibNode expanders bake
    # unresolved tokens into loop bounds.
    ShapeMidExpressionRewriter(shapes).visit(tree)
    # ...and fold the same reads inside the table's own tokens, so the table agrees with the
    # body it describes. A shape an expander reads as a CONSTANT (squeeze's unit axis) is only
    # a constant once this runs.
    fold_shape_reads_in_table(shapes)
    # Re-run the tuple splitter now local shapes are known: the first pass only knew declared
    # arrays, leaving ``n, c, oh, ow = x.shape`` on an inlined local as an unemittable Tuple.
    tuple_rewriter = ShapeTableTupleSplit(shapes)
    tuple_rewriter.visit(tree)
    ctx.kir.int_locals += [n for n in tuple_rewriter.int_locals if n not in ctx.kir.int_locals]
    TupleLocalPropagator().run(tree)
    TupleSubscriptFolder().visit(tree)
    ast.fix_missing_locations(tree)
    # Re-resolve inlined-scalar dims after reshape-shape locals folded (``__inl5_k = shp[-1]``
    # -> ``nstate``); the earlier phase ran before that fold and left a use-before-def allocation.
    ctx.inl_defs = collect_inlined_scalar_defs(tree)
    if ctx.inl_defs and ctx.resolve_inl_table is not None:
        ctx.resolve_inl_table(ctx.lib_shape_table)


def lp_libnode_expand(ctx: LoweringContext) -> None:
    """Reshape normalisation, then the LibNode expander (reductions /
    matmul / linalg); a second free-name promotion for structural scalars."""
    tree = ctx.tree
    # Normalize ``X.reshape(a, b)`` method form to ``np.reshape(X, (a, b))`` so the
    # single expand_reshape path serves lulesh's varargs spelling.
    ReshapeMethodRewriter().visit(tree)
    # A reshape or a slice view is lowered as a copy; a store through the view must still reach the array it views.
    write_back_views(tree, ctx.lib_shape_table)
    # ... and the reduction methods, for the same reason: one function-form path per op instead of
    # a receiver-shape special case in every expander.
    ArrayMethodRewriter(set(ctx.original_kir.sparse or {})).visit(tree)
    ast.fix_missing_locations(tree)
    # Seed INTEGER/UINT element dtypes of parameter arrays into ``local_dtypes`` so the
    # library-node hoister tags reduction temps with the right dtype (otherwise Fortran's
    # ``merge(int, real)`` is a kind mismatch). Float tags would flip untagged-float paths;
    # arrays are declared from the ABI signature, not ``local_dtypes``.
    for arr in ctx.kir.arrays:
        if dtypes.is_integer(arr.dtype):
            ctx.local_dtypes.setdefault(arr.name, arr.dtype)
    # Library-node expansion -- reductions, matmul, etc. -- runs before
    # ``ZerosRewriter`` so any matmul temps the rewriter introduces are picked up
    # by the zeros pass as local arrays.
    ctx.lib_rewriter = LibNodeRewriter(
        ctx.lib_shape_table,
        scalar_helpers=scalar_return_helpers(ctx),
        known_arrays=set(ctx.arrays_shapes.keys()),
        local_dtypes=ctx.local_dtypes,
        sparse=ctx.original_kir.sparse,
        dim_aliases=ctx.dim_aliases,
        native_call=ctx.native_call,
        native_dtypes={**{arr.name: arr.dtype for arr in ctx.kir.arrays}, **ctx.local_dtypes},
        blas=ctx.blas,
        blas_float=signature_float_dtype(ctx.kir),
        blas_complex=ctx.blas_complex,
        opmath=ctx.kir.opmath,
        fft_library=ctx.fft_library,
        fft_library_nd=ctx.fft_library_nd,
        sort_library=ctx.sort_library,
        lapack_library=ctx.lapack_library,
        extent_values={
            name: value
            for name, value in {**ctx.kir.pinned_consts, **ctx.kir.shape_only_consts}.items()
            if isinstance(value, int) and not isinstance(value, bool)
        },
    )
    ctx.lib_rewriter.visit(tree)
    # Second math rename: an intrinsic whose argument becomes a scalar only after library
    #: nodes expand (a 1-D x 1-D matmul lowers to a scalar dot temp, leaving ``np.sqrt(__mm2)``).
    #: Re-running the same rewriter keeps deferring on array-valued arguments.
    MathRewriter(
        set(ctx.arrays_shapes.keys()) | set(ctx.lib_shape_table.keys()), user_functions=user_functions(ctx)
    ).visit(tree)
    # Second free-name promotion: sparse matvec dispatchers introduce structural symbols
    # (SELL-C-sigma slice height ``C``) only after the hoister. Matmul/JDS temps are locals and
    # excluded; only genuinely free Load names are promoted.
    promote_free_names_to_params(ctx.kir)
    fix_real_scalar_dtypes(ctx)


def fix_real_scalar_dtypes(ctx: LoweringContext) -> None:
    """Re-derive the dtype of a local (scalar or array) that LibNodeRewriter tagged complex from a
    complex source but whose value is actually real (``.real``/``.imag``, ``abs``/``hypot``,
    ``np.float64(...)`` cast). Retags to the matching real width when :func:`walk_complex`
    disagrees with a complex tag, iterating to a fixpoint. Accumulator self-references
    (``acc = acc + real[...]``) resolve real; genuinely complex injected values stay complex.
    Drops stale conjugation on now-real operands (:class:`RealConjDropper`).
    """
    tree = ctx.tree
    ld = ctx.local_dtypes
    # Kernel-parameter array dtypes live outside ``local_dtypes``; resolve names
    # through both so a complex INPUT read on a candidate's RHS is seen as complex
    # (else the walk would call it real and unsoundly narrow the candidate).
    array_dtypes = {a.name: a.dtype for a in ctx.kir.arrays}

    def name_dtype(nm: str) -> str | None:
        dt = ld.get(nm)
        return dt if dt is not None else array_dtypes.get(nm)

    # Complex-tagged locals of known real width are candidates (scalars and temp arrays alike);
    # kernel input/output arrays are excluded to preserve the marshalled ABI.
    candidates = {n for n, dt in ld.items() if dt in REAL_FOR_COMPLEX and n not in array_dtypes}
    # Exclude names FFT_LIBRARY_MARKER writes: the marker is a bare ``Expr`` invisible to the
    # ``writes`` walk, so its complex output temp's zeros-init looks like a real write and would
    # be narrowed. Every 1-D FFT library output is complex by construction.
    candidates -= {
        call.args[0].id
        for call in walk_nodes(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id in (FFT_LIBRARY_MARKER, FFTN_LIBRARY_MARKER)
        and call.args
        and isinstance(call.args[0], ast.Name)
    }
    # Same for a gemm marker's output (its third argument): MATMUL of complex operands is complex.
    candidates -= {
        call.args[2].id
        for call in walk_nodes(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id in (BLAS_GEMM_MARKER, BLAS_GEMM_STRIDED_MARKER)
        and len(call.args) > 2
        and isinstance(call.args[2], ast.Name)
    }
    # A local handed to a kept helper's COMPLEX array parameter is written by the helper (the
    # ``writes`` walk cannot see it) and must not be narrowed to real.
    helpers_by_name = {h.kernel_name: h for h in ctx.original_kir.helpers}
    for call in walk_nodes(tree):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in helpers_by_name):
            continue
        callee = helpers_by_name[call.func.id]
        complex_params = {a.name for a in callee.arrays if a.dtype in REAL_FOR_COMPLEX}
        for pname, arg in zip(callee.abi_param_order(), call.args, strict=False):
            if pname in complex_params and isinstance(arg, ast.Name):
                candidates.discard(arg.id)
    # Every value WRITTEN to a candidate -- a whole-name ``x = e`` / ``x += e`` or
    # a per-element ``x[i] = e`` / ``x[i] += e`` (an array is written elementwise).
    # A candidate is real only if EVERY write is real.
    writes: dict[str, list[ast.expr]] = {}
    for stmt in walk_nodes(tree):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt: ast.expr = stmt.targets[0]
        elif isinstance(stmt, ast.AugAssign):
            tgt = stmt.target
        else:
            continue
        base = (
            tgt.id
            if isinstance(tgt, ast.Name)
            else tgt.value.id
            if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name)
            else None
        )
        if base in candidates:
            writes.setdefault(base, []).append(stmt.value)

    def all_writes_real(name: str, vals: Sequence[ast.expr]) -> bool:
        # The candidate's own self-reference is neutral (resolved real): it carries
        # the running accumulator value, so a mean / sum of a real array is real,
        # yet every OTHER operand must resolve real for the write to be real.
        def resolve(nm: str) -> str | None:
            return None if nm == name else name_dtype(nm)

        return all(walk_complex(v, resolve) is None for v in vals)

    changed = True
    while changed and candidates:
        changed = False
        for name in list(candidates):
            vals = writes.get(name)
            # Fixpoint: ``tau = (aqq - app) / (2 * m)`` -- or the GENPOT ``v`` array
            # and its ``v.mean()`` temp -- read real only once the locals they
            # derive from have themselves been retagged real (this pass).
            if vals and all_writes_real(name, vals):
                ld[name] = REAL_FOR_COMPLEX[ld[name]]
                candidates.discard(name)
                changed = True
    RealConjDropper(ld).visit(tree)
    # A library call materialised to a temp in subscript-base position arrives with a harvest
    # shape, so its Ellipsis can now expand (normalize-index-access only fires on a Name base).
    EllipsisExpander(ctx.lib_shape_table).visit(tree)
    ast.fix_missing_locations(tree)


def lp_scatter_at(ctx: LoweringContext) -> None:
    """Lower ``np.<op>.at`` scatters (:class:`ScatterAtRewriter`). Runs after
    ``lp_libnode_expand`` so local idx/value temp shapes and materialised ``np.arange`` arrays
    exist.
    """
    # Collect ``name = <base>.reshape(-1)`` / ``np.broadcast_to(base, shape)`` locals read bare
    # inside ``.at()`` so ``ScatterAtRewriter`` looks through the alias.
    wrapper_defs: dict[str, ast.expr] = {}
    for stmt in walk_nodes(ctx.tree):
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and ScatterAtRewriter.unwrap_wrapper_call(stmt.value) is not None
        ):
            wrapper_defs[stmt.targets[0].id] = stmt.value
    ScatterAtRewriter(ctx.lib_shape_table, ctx.bool_names, wrapper_defs).visit(ctx.tree)
    ast.fix_missing_locations(ctx.tree)
    # Drop a wrapper alias (``np.broadcast_to``/``.reshape(-1)``) whose only uses were peeled
    # ``.at()`` operands; otherwise its definition is dead and unlowerable.
    still_read = {n.id for n in walk_nodes(ctx.tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    dead = set(wrapper_defs) - still_read
    if dead:

        class DropDeadWrapperAssign(ast.NodeTransformer):
            __slots__ = ()

            def visit_Assign(self, node: ast.Assign) -> ast.Assign | None:
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in dead:
                    return None
                return node

        DropDeadWrapperAssign().visit(ctx.tree)


def lp_whole_array_and_zeros(ctx: LoweringContext) -> None:
    """Whole-array assignment expansion, the zeros harvest, and the merged
    local-array declaration tables (``zeros_locals`` / ``zeros_fills`` /
    ``scalar_call_temps`` / ``shapes``)."""
    tree = ctx.tree
    # Whole-array Augmented/plain assignment between same-shape arrays (``x1 += temp`` /
    # ``out = a``) is numpy's elementwise form: expand to a loop nest. Pass real kernel arrays so
    # the rewriter knows which aliases are fresh locals.
    real_arrays = set(ctx.arrays_shapes.keys())
    # Boolean masking: ``arr[mask_expr] = value`` -> per-element loop with an ``if
    # mask_expr[i]:`` guard. Runs before the whole-array rewriter so the LHS is a
    # plain scalar subscript downstream.
    BooleanMaskRewriter(ctx.lib_shape_table, ctx.bool_names).visit(tree)
    ctx.wa_rewriter = WholeArrayAssignRewriter(
        ctx.lib_shape_table,
        real_arrays,
        local_dtypes=ctx.local_dtypes,
        scalar_defs=collect_inlined_scalar_defs(tree, None),
        scalar_helpers=scalar_return_helpers(ctx),
    )
    ctx.wa_rewriter.visit(tree)
    # Fold shapes the whole-array pass inferred for new locals back into the shared table so
    # harvest/fusion size them (otherwise a denominator stays a bare pointer).
    for nm_, shp_ in ctx.wa_rewriter.discovered_shapes.items():
        ctx.lib_shape_table.setdefault(nm_, shp_)
    ctx.zeros = ZerosRewriter(ctx.lib_shape_table)
    ctx.zeros.visit(tree)
    # Merge matmul-hoisted temps with the np.zeros locals -- both become C stack
    # arrays / Fortran locals in the prelude.
    zeros_locals = dict(ctx.zeros.zeros)
    lib_rewriter = required(ctx.lib_rewriter, "lib_rewriter")
    zeros_locals.update(lib_rewriter.matmul_temps)
    zeros_locals.update(lib_rewriter.fresh_local_allocs)
    zeros_locals.update(ctx.scalar_temps)
    # setdefault, not update: an alias local (``padded = x``) must not overwrite an allocation's
    # shape (conv_standard_1d padding), which would size the padded buffer as the input.
    for nm_, shp_ in ctx.wa_rewriter.alias_locals.items():
        zeros_locals.setdefault(nm_, shp_)
    # Pre-pass harvested local arrays (corr = np.eye(M, ...), imgOut = np.copy(...),
    # etc.) that the LibNode expanders didn't rewrite. They must still be declared
    # so the emitter sees them.
    for name, shape in ctx.lib_shape_table.items():
        if name not in zeros_locals and name not in ctx.arrays_shapes:
            zeros_locals[name] = tuple(shape) if shape else ("1",)
    ctx.zeros_locals = zeros_locals
    ctx.kir.zeros_locals = zeros_locals
    # Fill kind per local: only the explicit ``np.<ctor>`` path carries a kind; other sources
    # are write-before-read temps defaulting to ``empty``. Used only when a local aliases an
    # output parameter.
    ctx.kir.zeros_fills = dict(ctx.zeros.fills)
    tag_complex_locals(ctx.kir, zeros_locals, ctx.zeros.dtype_src, ctx.zeros.dtype_literal)
    # Scalar call-hoist temps: declared as plain double locals by the emit walker
    # via its implicit-local logic (they appear as a bare Name on the LHS of an
    # Assign whose RHS is a Call).
    ctx.kir.scalar_call_temps = list(lib_rewriter.scalar_call_temps)
    # Re-collect the shape table -- np.zeros locals are included for slice fusion.
    shapes: dict[str, tuple[str, ...]] = dict(ctx.arrays_shapes)
    for name, shape in ctx.zeros.zeros.items():
        shapes[name] = tuple(shape) if shape else ("1",)
    # Also include any shapes harvested by the pre-pass (np.eye / np.copy /
    # np.transpose / np.linalg.* etc) that aren't in arrays_shapes / zeros locals --
    # needed when slice fusion encounters omitted-stop slices on such temps.
    for name, shape in ctx.lib_shape_table.items():
        if name not in shapes:
            shapes[name] = tuple(shape)
    ctx.shapes = shapes


def lp_slice_normalize_and_lift(ctx: LoweringContext) -> None:
    """Normalise subscript forms, lift array-valued slice RHS to fresh locals, and
    re-resolve ``.size`` / ``.shape`` / ``__inl`` tokens over the new locals."""
    tree = ctx.tree
    shapes = ctx.shapes
    # Normalise subscripts BEFORE the slice lifter so row/column reads are materialised into
    # locals: flatten chained subscripts, then fold scalar-prefix sub-array aliases.
    # Trailing-slice padding already ran in ``normalize-index-access``.
    ChainedSubscriptFlattener(shapes, bool_names=ctx.bool_names, explicit_trailing_axes=True).visit(tree)
    fold_subarray_aliases(tree, shapes)
    # Fold a name bound to a partial/strided view into every further-subscripted use
    # (composing offsets/strides). Remove folded-away materialised staging locals from
    # ``zeros_locals`` so no unused malloc/free is emitted.
    for dead_ in fold_slice_view_aliases(tree, shapes):
        ctx.kir.zeros_locals.pop(dead_, None)
        ctx.kir.zeros_fills.pop(dead_, None)
        shapes.pop(dead_, None)
    # Lift array-valued RHS on bare-Name LHS to ``Name = np.zeros(extent); Name[:] = expr`` so
    # slice fusion lowers the per-element loop.
    lifter = LiftFreshArrayFromSlices(shapes, local_dtypes=ctx.local_dtypes, scalar_helpers=scalar_return_helpers(ctx))
    new_locals = lifter.run(tree)
    if new_locals:
        for name, shape in new_locals.items():
            shapes[name] = tuple(shape)
            ctx.zeros_locals[name] = tuple(shape)
    # ``zeros_locals`` / ``local_dtypes`` are the IR's own objects, so lifter additions are
    # already visible to the emitter. Re-resolve ``.size``/``.shape``/``len()`` over the
    # now-materialised locals (the earlier pass saw only params); resolved refs are bare Names.
    ShapeMidExpressionRewriter(shapes).visit(tree)
    # ``ZerosRewriter`` re-derives the ``np.empty`` shape from the AST, reintroducing
    # ``__inl<k>_`` tokens in ``zeros_locals``/``shapes``: resolve them to pure params so
    # top-of-function malloc is sized from real parameters.
    if ctx.inl_defs:
        resolve_inl_table = required(ctx.resolve_inl_table, "resolve_inl_table")
        resolve_inl_table(ctx.zeros_locals)
        resolve_inl_table(shapes)


def fold_local_shape_attr_tokens(
    tuple_tables: list[dict[str, tuple[str, ...]]], reassign_shapes: dict[str, list[tuple[str, ...]]] | None
) -> None:
    """Fold surviving ``arr.shape[i]`` tokens in finalised shape tables against resolved local-array
    shapes (the inl resolver only resolves parameter shapes). Covers allocation extents and
    subscript strides; iterated to a bounded fixpoint, leaving unknown bases untouched.
    """
    for unused in range(SHALLOW_ROUNDS):
        seed: dict[str, tuple[str, ...]] = {}
        for t in tuple_tables:
            seed.update(t)
        changed = False
        for t in tuple_tables:
            for nm in t:
                new = resolve_shape_attr_tokens(t[nm], seed)
                if new != t[nm]:
                    t[nm] = new
                    changed = True
        if reassign_shapes:
            for nm in reassign_shapes:
                new_list = [tuple(resolve_shape_attr_tokens(s, seed)) for s in reassign_shapes[nm]]
                if new_list != reassign_shapes[nm]:
                    reassign_shapes[nm] = new_list
                    changed = True
        if not changed:
            break


def lp_slice_fusion_and_resolve(ctx: LoweringContext) -> None:
    """Slice fusion, source-order ``arr.shape[i]`` resolution, and forcing
    index-array locals to int64."""
    tree = ctx.tree
    shapes = ctx.shapes
    fusion = SliceFusion(shapes)
    fusion.visit(tree)
    # The temps an overlapping RHS was staged through are locals like any other: sized here, and
    # typed like the array the statement writes (a complex or integer target keeps its values).
    for temp, (temp_shape, source) in fusion.overlap_temps.items():
        shapes[temp] = temp_shape
        ctx.zeros_locals[temp] = temp_shape
        if source in ctx.local_dtypes:
            ctx.local_dtypes[temp] = ctx.local_dtypes[source]
    # Final pass: resolve surviving ``arr.shape[i]`` references to harvested shape tokens
    # (the emit walker cannot emit an Attribute). Seed the source-order resolver with
    # bench-info parameter shapes only so ``x.shape[i]`` resolves against ``x``'s shape at
    # that statement, not its final reassignment. Stash a fresh reassign FIFO copy on the IR
    # for the emit walker's per-statement subscript flattening.
    wa_rewriter = required(ctx.wa_rewriter, "wa_rewriter")
    ctx.kir.reassign_shapes = {k: list(v) for k, v in wa_rewriter._reassign_shapes.items()}
    ResolveArrShape(
        shapes,
        param_shapes={k: tuple(v) for k, v in ctx.arrays_shapes.items()},
        zeros_locals={k: tuple(v) for k, v in ctx.zeros_locals.items()},
        reassign_shapes={k: list(v) for k, v in wa_rewriter._reassign_shapes.items()},
    ).visit(tree)
    ast.fix_missing_locations(tree)
    # Force index-array LOCALS to int64 (param-only detection misses locals used as subscripts;
    # C/Fortran reject float subscripts). Keep insertion order: the fp8 prelude and Fortran
    # declaration block iterate ``local_dtypes``.
    idx_locals: OrderedSet[str] = OrderedSet()
    for node in walk_nodes(tree):
        if isinstance(node, ast.Subscript):
            sl = node.slice
            elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            for e in elts:
                if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name):
                    idx_locals.add(e.value.id)  # A[B[i]] -> B is an index array
                elif isinstance(e, ast.Name):
                    idx_locals.add(e.id)  # A[B] (whole-array gather) -> B
    for nm_ in idx_locals:
        # A name proven boolean is a mask, never an index set; retyping it int64 makes ``bin_id[valid]``
        # gather through 0/1 truth values (silent wrong answer).
        if nm_ in ctx.bool_names:
            continue
        if nm_ in shapes or nm_ in ctx.local_dtypes:
            dt_ = ctx.local_dtypes.get(nm_)
            if not (dt_ and dtypes.is_integer(dt_)):
                ctx.local_dtypes[nm_] = "int64"
    # Resolve any ``arr.shape[i]`` token left in the malloc / stride tables against
    # the now-fully-known LOCAL shapes (M => (k, k)), so eigh temps aliased off a
    # late-resolved chained-matmul operand allocate + index with concrete extents.
    fold_local_shape_attr_tokens([ctx.arrays_shapes, shapes, ctx.zeros_locals], ctx.kir.reassign_shapes)


def lp_loop_fusion(ctx: LoweringContext) -> None:
    """Greedy loop fusion: merge consecutive nests with provably agreeing iteration counts and
    affine-consistent reads, contracting a producer read nowhere else. Runs after slice fusion,
    before forward substitution.
    """
    params = {a.name for a in ctx.kir.arrays} | set(ctx.kir.sparse or {})
    tables: list[dict[str, Any]] = [
        ctx.shapes,
        ctx.zeros_locals,
        ctx.lib_shape_table,
        ctx.kir.zeros_fills,
        ctx.kir.reassign_shapes,
    ]
    LoopFusion(params=params, shape_tables=tables, local_dtypes=ctx.local_dtypes).run(ctx.tree)
    # Then the chains it leaves: reduction consumers and producers, and arrays read by two nests.
    NestFusion(params=params, shape_tables=tables, local_dtypes=ctx.local_dtypes).run(ctx.tree)


def lp_promote_true_division(ctx: LoweringContext) -> None:
    """Promote all-integer ``/`` to a floating divide (numpy true division).

    Runs early, before library/slice/reshape passes synthesize integer index divisions, so it
    only touches source divisions. The dtype table widens ``local_dtypes`` with declared scalar
    params and provably-float scalars, since untagged non-array names read as integer.
    """
    array_names = set(ctx.lib_shape_table) | set(ctx.arrays_shapes)
    tags: dict[str, str] = {s.name: s.dtype for s in ctx.kir.scalars}
    tags.update(ctx.local_dtypes)  # the harvested tags win over the declaration
    ScalarFloatTagger(tags, array_names).visit(ctx.tree)
    TrueDivisionPromoter(tags, array_names).visit(ctx.tree)
    ast.fix_missing_locations(ctx.tree)


def lp_forward_substitute_invariant_scalars(ctx: LoweringContext) -> None:
    """Replay loop-invariant scalars deeper (POLYCC-001/006); slice fusion made them deep."""
    tables = (ctx.arrays_shapes, ctx.shapes, ctx.zeros_locals, ctx.lib_shape_table, ctx.kir.reassign_shapes)
    # Owning a shape means array; appearing in one sizes a declaration (dwt2d's ``s``).
    blocked = set(ctx.kir.sparse or {}) | {a.name for a in ctx.kir.arrays}
    for table in tables:
        blocked |= set(table)
        for value in table.values():
            for token in value if isinstance(value, (list, tuple)) else [value]:
                for tok in token if isinstance(token, (list, tuple)) else [token]:
                    blocked |= set(DIM_IDENT_RE.findall(str(tok)))
    subst = ForwardSubstituteInvariantScalars(blocked, set(ctx.kir.input_args)).run(ctx.tree)
    if not subst.substituted:
        return
    # Its declaration would now be an unused local, and unused is a warning is an error.
    gone = subst.substituted
    ctx.kir.int_locals = [n for n in ctx.kir.int_locals if n not in gone]
    ctx.kir.scalar_call_temps = [n for n in ctx.kir.scalar_call_temps if n not in gone]
    for name in gone:
        ctx.local_dtypes.pop(name, None)


def lp_scalarized_math_rename(ctx: LoweringContext) -> None:
    """Third math rename after slice fusion makes compared operands scalar (otherwise the call reaches
    the emitter unsupported).
    """
    MathRewriter(
        set(ctx.arrays_shapes.keys()) | set(ctx.lib_shape_table.keys()), user_functions=user_functions(ctx)
    ).visit(ctx.tree)


def lp_contract_elementwise_temporaries(ctx: LoweringContext) -> None:
    """Recompute single-read elementwise scratch locals at their read instead of storing them, once the
    statements are loop nests and the math names final (:func:`contract_elementwise_temporaries`)."""
    contract_elementwise_temporaries(ctx.kir)


def lp_lower_helpers(ctx: LoweringContext) -> None:
    """Lower each non-inlinable helper the same way -- it is a self-contained
    sub-kernel (own params + body). Its early ``return`` survives lowering (the
    return-extraction is a parse_kernel step, not a lowering pass)."""
    for helper in ctx.original_kir.helpers:
        retype_int_helper_scalars(helper)
        retype_helper_temporaries(helper, ctx.kir)
    for helper in ctx.original_kir.helpers:
        refuse_unbindable_argument_dtypes(helper, [ctx.kir, *ctx.original_kir.helpers])
        refuse_real_result_used_as_integer(helper, [ctx.kir, *ctx.original_kir.helpers])
    # A helper body calls its SIBLINGS, and its own IR lists none of them; hand the by-value
    # scalar ones down so the shape passes read such a call as rank 0 rather than elementwise.
    siblings = scalar_return_helpers(ctx)
    # Under the kernel's own transform switches: a helper's FFT, sort or LAPACK call is the same call as the kernel's, and
    # lowered to a loop nest it is a naive transform the kernel does not run (qe_cegterg's ``_fft_r2g`` spent its time in
    # ``cexp``). The gemm and intrinsic switches stay the helpers' own: a helper's local has no element type to give a gemm.
    ctx.kir.helpers = [
        lower(
            h,
            fft_library=ctx.fft_library,
            scalar_helpers=siblings,
            fft_library_nd=ctx.fft_library_nd,
            sort_library=ctx.sort_library,
            lapack_library=ctx.lapack_library,
        )
        for h in ctx.original_kir.helpers
    ]


#: The lowering pipeline as data: ordered ``(name, phase)`` pairs over a shared
#: :class:`LoweringContext`. Order is load-bearing (shape registration before slice passes).
LOWER_PHASES: list[tuple[str, Callable[["LoweringContext"], None]]] = [
    ("seed-shape-table", lp_seed_shape_table),
    ("normalize-calls", lp_normalize_calls),
    ("promote-params", lp_promote_params),
    ("pre-libnode-normalize", lp_pre_libnode_normalize),
    ("seed-dtypes-and-harvest", lp_seed_dtypes_and_harvest),
    ("promote-true-division", lp_promote_true_division),
    ("resolve-inlined-shapes", lp_resolve_inlined_shapes),
    ("normalize-index-access", lp_normalize_index_access),
    ("libnode-expand", lp_libnode_expand),
    ("scatter-at", lp_scatter_at),
    ("whole-array-and-zeros", lp_whole_array_and_zeros),
    ("slice-normalize-and-lift", lp_slice_normalize_and_lift),
    ("slice-fusion-and-resolve", lp_slice_fusion_and_resolve),
    # Contract before loop fusion as well as after: fusion inserts scalars into a producer
    #: nest's body, breaking the perfect nest contraction recognises.
    ("contract-elementwise-temporaries-early", lp_contract_elementwise_temporaries),
    ("loop-fusion", lp_loop_fusion),
    ("forward-substitute-invariant-scalars", lp_forward_substitute_invariant_scalars),
    ("scalarized-math-rename", lp_scalarized_math_rename),
    ("contract-elementwise-temporaries", lp_contract_elementwise_temporaries),
    ("lower-helpers", lp_lower_helpers),
]


def dtype_verdict(tag: str) -> str | None:
    """``"complex"`` / ``"real"`` for a dtype token, ``None`` for one naming no width here (e.g.
    fp8/unknown framework precision globals).
    """
    if tag in ("np_complex", "np_float"):
        return "complex" if tag == "np_complex" else "real"
    try:
        return "complex" if dtypes.canonical(tag).startswith("complex") else "real"
    except (KeyError, TypeError):
        return None


def elementwise_store(node: ast.AST) -> tuple[str, ast.expr] | None:
    """``(name, value)`` of an elementwise store into ``name[...]``, or None. AugAssign counts: a matmul temp
    is ZEROED by a plain assign and then ACCUMULATED into, so the accumulate is the only statement that
    carries its operands' dtype."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        tgt = node.targets[0]
    elif isinstance(node, ast.AugAssign):
        tgt = node.target
    else:
        return None
    if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
        return tgt.value.id, node.value
    return None


def tag_complex_locals(
    kir: KernelIR, zeros_locals: dict[str, tuple[str, ...]], dtype_src: dict[str, str], dtype_literal: dict[str, str]
) -> None:
    """Give every complex zeros-local its complex dtype, overriding the kernel's default float
    width, only where nothing pinned the name already.
    """
    from hpcagent_bench.translators.numpyto_common.numpy_desugar import (
        dtype_kind,
        dtype_table_,
    )  # here: numpy_desugar imports this module

    try:
        complex_tag = dtypes.complex_dtype_for(kir.float_precision or "float64")
    except KeyError:
        return  # no nameable complex width at this precision -- nothing to tag

    # Two sources, run together to a fixpoint because each feeds the other: a ``zeros_like`` chain
    # (``scaled`` from ``bu`` from the eigh work matrix from the operand) resolves link by link, and
    # the assignment walk carries the answer across the matmul temps in between.
    seed = {a.name: ("complex" if dtype_verdict(a.dtype) == "complex" else "float") for a in kir.arrays}
    seed.update({n: "complex" for n, t in kir.local_dtypes.items() if dtype_verdict(t) == "complex"})
    # Names whose constructor stated a real dtype are settled; inference must not reach them.
    pinned_real = {n for n, lit in dtype_literal.items() if dtype_verdict(lit) == "real"}
    seed.update(dict.fromkeys(pinned_real, "float"))

    stores = [store for store in map(elementwise_store, walk_nodes(kir.tree)) if store is not None]
    for unused in range(FIXPOINT_ROUNDS):
        # Compare the WHOLE mapping, not its size: propagation stops adding names and only flips
        # real -> complex, so size comparison stops one link before fixpoint and leaves a buffer real.
        before = dict(seed)
        seed.update({n: k for n, k in dtype_table_(kir.tree, seed).items() if k})
        for name, src in dtype_src.items():
            if seed.get(src) == "complex":
                seed[name] = "complex"
        # A buffer written elementwise from a complex value is complex; by now most assignments
        #: are store loops where the name appears only as a subscript base.
        for base, value in stores:
            if base not in pinned_real and dtype_kind(value, seed) == "complex":
                seed[base] = "complex"
        if seed == before:
            break
    for name in zeros_locals:
        if name not in pinned_real and seed.get(name) == "complex":
            kir.local_dtypes.setdefault(name, complex_tag)


def lower(
    kir: KernelIR,
    native_call: Callable[[tuple[str, str], ast.Call, dict[str, tuple[str, ...]], dict[str, str]], bool] | None = None,
    blas: bool = False,
    fft_library: bool = False,
    scalar_helpers: set[str] | None = None,
    fft_library_nd: bool = False,
    blas_complex: bool = False,
    sort_library: bool = False,
    lapack_library: bool = False,
) -> KernelIR:
    """Return a lowered copy of ``kir`` ready for backend emission.

    ``native_call(key, call, shapes, dtypes)`` lets a target claim a numpy call it renders
    itself (left unexpanded for the emitter); default claims nothing. ``blas`` / ``blas_complex``
    render dense 2-D (complex) contractions as ``BLAS_GEMM_MARKER``; ``fft_library`` /
    ``fft_library_nd`` render whole-array FFTs as FFT library markers; ``sort_library`` renders
    last-axis sort/argsort as ``SORT_LIBRARY_MARKER``; ``lapack_library`` renders
    ``np.linalg.solve`` as ``SOLVE_LIBRARY_MARKER``. :data:`LOWER_PHASES` is the ordered phase
    sequence over one shared :class:`LoweringContext`.
    """
    # One lower() call == one translation unit, so this is where the lib_nodes scratch-name
    # counters start over; leaving them running makes the text depend on emission order.
    reset_temp_counters()
    ctx = LoweringContext(kir, copy.deepcopy(kir))
    ctx.native_call = native_call
    ctx.blas = blas
    ctx.blas_complex = blas_complex
    ctx.fft_library = fft_library
    ctx.fft_library_nd = fft_library_nd
    ctx.sort_library = sort_library
    ctx.lapack_library = lapack_library
    ctx.sibling_scalar_helpers = set(scalar_helpers or ())
    for name_, phase in LOWER_PHASES:
        phase(ctx)
    # The phases promote body shape names to symbols (:func:`promote_free_names_to_params`,
    # :func:`promote_shape_symbols_to_params`), which the manifest never saw. Re-stamp so a
    # promoted dimension carries the same positivity as a declared one.
    stamp_symbol_assumptions(ctx.kir)
    return ctx.kir
