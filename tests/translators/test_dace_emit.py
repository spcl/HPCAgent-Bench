# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Structural validation of the NumpyToDace emitter."""

import ast
import importlib.util
import json
import pathlib
import re
import sys
import textwrap
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from hpcagent_bench.frameworks import generate_framework
from hpcagent_bench.spec import BenchSpec
from hpcagent_bench.translators.numpyto_c.dace.emit import emit_dace, size_assertions
from hpcagent_bench.translators.numpyto_c.dace.extents import (
    LowerCallsDaceCannotReplace,
    freeze_pinned_extent_scalars,
    freeze_shape_only_parameters,
)
from hpcagent_bench.translators.numpyto_c.dace.render import RenderedProgram
from hpcagent_bench.translators.numpyto_c.dace.reshape import (
    DesugarContractionFreeEinsum,
    DesugarReverseSlice,
    DesugarUnreplacedCalls,
    DivisibleStridedSpan,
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
    ElementOfZeroDim,
    FoldLiteralMath,
    RewriteBuiltinDtype,
    RewriteFrameworkDtype,
    SplitTupleAssign,
    array_annotation,
    declared_extent,
)
from hpcagent_bench.translators.numpyto_c.dace.shape_reads import (
    BroadcastScalarWhere,
    ResolveShapeReads,
    float_names,
    widen_int_seeds,
)
from hpcagent_bench.translators.numpyto_c.dace.symbols import (
    SplitReassignedSize,
    inline_slice_only_extents,
    plan_size_promotion,
    sliced_extents,
)
from hpcagent_bench.translators.numpyto_c.dace.views import (
    PointwiseScatterToLoop,
    copy_view_bindings,
    dace_chained_assign_split,
    loop_target_ranks,
    mixed_view_names,
    uniquify_nested_loop_targets,
    value_binding,
    version_reallocations,
    version_rebound_names,
    version_rebound_views,
)
from hpcagent_bench.translators.numpyto_common.frontend import (
    parse_kernel,
    symbol_sign_from_bindings,
)
from hpcagent_bench.translators.numpyto_common.ir import (
    ArrayDesc,
    KernelIR,
    SymbolDesc,
    stamp_symbol_assumptions,
)
from hpcagent_bench.translators.numpyto_common.numpy_desugar import rank_table
from tests.translators.bench_yaml import bench_info_for, foundation_kernels, kir_for
from tests.translators.source_module import evaluate, run_source

if TYPE_CHECKING:
    from dace import SDFG

KERNELS = foundation_kernels()


def emitted_renames(src: str) -> dict:
    """``{manifest name: emitted name}`` the emitted module exports, or ``{}``."""
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__hpcagent_bench_renames__" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    return {}


def emit_(short: str) -> tuple[KernelIR, str]:
    # Drive off the co-located YAML; emit_bridge synthesizes the transient JSON the emitter reads.
    with bench_info_for(short) as (unused, numpy_py, bi):
        kir = parse_kernel(numpy_py, bi, open_mesh_grids=False)
    return kir, emit_dace(kir)


@pytest.mark.skipif(not KERNELS, reason="no loop_level_reasoning kernels")
@pytest.mark.parametrize("short", KERNELS)
def test_emits_valid_dc_program_with_symbols_dropped(short: str) -> None:
    kir, src = emit_(short)
    tree = ast.parse(src)  # must be valid Python
    progs = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and any("program" in ast.unparse(d) for d in n.decorator_list)
    ]
    # ONE program, and that is a claim about loop_level_reasoning rather than about the emitter: the track is single
    # loop nests, so no kernel here keeps a helper for the emitter to give one to.
    assert not kir.helpers, (
        f"{short}: a loop_level_reasoning kernel kept helpers: {[h.kernel_name for h in kir.helpers]}"
    )
    assert len(progs) == 1, f"{short}: expected one @dc.program, got {[p.name for p in progs]}"
    fn = progs[0]
    assert fn.name == kir.kernel_name
    params = {a.arg for a in fn.args.args}
    renames = emitted_renames(src)
    sym_names = {renames.get(s.name, s.name) for s in kir.symbols}
    # Symbols must NOT be program parameters (they are module-level dc.symbol).
    assert not (params & sym_names), f"{short}: symbols leaked into signature: {params & sym_names}"
    # Every array + scalar arg IS a parameter, under the spelling the emitter published for it; a renamed argument the
    # map does not name is one the caller can no longer pass.
    for a in kir.arrays:
        assert renames.get(a.name, a.name) in params, f"{short}: array {a.name} missing from sig"
    for s in kir.scalars:
        assert renames.get(s.name, s.name) in params, f"{short}: scalar {s.name} missing from sig"
    # Each symbol is declared via dc.symbol at module scope -- EXCEPT one lowering promoted out of a pinned config knob,
    # which is a constant with a known value and is emitted as one.
    pinned = dict(kir.pinned_consts or {})
    for s in sym_names:
        if s in pinned:
            assert f"\n{s} = {pinned[s]!r}\n" in src, f"{short}: pinned {s} not emitted as a constant"
            assert f"dc.symbol('{s}'" not in src, f"{short}: pinned {s} is also declared a dc.symbol"
            assert f"'{s}'," not in src, f"{short}: pinned {s} is also declared a dc.symbol"
            continue
        assert f"'{s}'" in src, f"{short}: symbol {s} not declared via dc.symbol"
        assert "dc.symbol" in src, f"{short}: symbol {s} not declared via dc.symbol"
    assert not (set(renames) & {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}), (
        f"{short}: renamed names still read in the body"
    )


def test_a_config_knob_sign_holds_for_every_value_its_domain_takes() -> None:
    """The presets carry one representative per config knob; the sign must hold for all of them."""
    presets = {"S": {"K": 1}, "L": {"K": 1}}
    assert symbol_sign_from_bindings("K", presets) == "positive"
    assert symbol_sign_from_bindings("K", presets, None, {"K": [1, -1]}) == ""
    assert symbol_sign_from_bindings("K", presets, None, {"K": [1, 0]}) == "nonnegative"
    assert symbol_sign_from_bindings("K", presets, None, {"K": [1, 4]}) == "positive"


def test_promoted_shape_symbol_is_positive_without_a_manifest() -> None:
    kir = KernelIR(tree=ast.parse("def k():\n    pass").body[0], kernel_name="k")
    kir.arrays.append(ArrayDesc(name="a", dtype="float64", shape=("NBR", "NBR + 1")))
    kir.symbols.extend([SymbolDesc(name="NBR"), SymbolDesc(name="UNSEEN")])
    stamp_symbol_assumptions(kir)
    assert [s.assumption for s in kir.symbols] == ["positive", ""]


def test_a_declared_extent_spells_floor_division_the_way_the_frontend_does() -> None:
    pytest.importorskip("dace")
    import dace as dc
    import sympy
    from dace import symbolic

    text = "(L - 2 * (K - 1) - 1) // 2 + 1"
    emitted = array_annotation(ArrayDesc(name="out", dtype="float64", shape=(text,)))
    assert emitted == "dc_float[dc.symbolic.py_floor(L - 2 * (K - 1) - 1, 2) + 1]"
    scope = {
        "dc": dc,
        "L": dc.symbol("L", dtype=dc.int64, positive=True),
        "K": dc.symbol("K", dtype=dc.int64, positive=True),
    }
    extent = evaluate(emitted[len("dc_float[") : -1], scope)
    assert extent.atoms(symbolic.py_floor)
    assert not extent.atoms(sympy.floor)
    # premise: the `//` this replaced is the sympy head the body's spelling never carries
    assert evaluate(text, scope).atoms(sympy.floor)


@pytest.mark.parametrize(("height", "kernel_size", "pool"), [(4, 3, 3), (5, 3, 2), (8, 3, 2)])
def test_a_declared_extent_floors_a_negative_dividend_like_python(height: int, kernel_size: int, pool: int) -> None:
    """conv2d_gn_scale_maxpool_clamp (12-15): the pooled extent ``(h - k + 1 - p) // p + 1`` has a negative dividend for
    a small image."""
    pytest.importorskip("dace")
    import dace as dc

    text = "(height - kernel_size + 1 - pool) // pool + 1"
    emitted = array_annotation(ArrayDesc(name="out", dtype="float64", shape=(text,)))
    scope = {"dc": dc, "height": height, "kernel_size": kernel_size, "pool": pool}
    assert int(evaluate(emitted[len("dc_float[") : -1], scope)) == (height - kernel_size + 1 - pool) // pool + 1


FEATURE_KERNELS = [
    "fft_1d",
    "fft_3d",
    "qe_vloc_psi_k_acc",
    "edge_laplacian",
    "icon_gather",
    "icon_scatter",
    "correlation",
    "covariance",
    "force_lj",
    "mandelbrot_escape_count",
    "mandelbrot_escape_stamp",
    "bfs",
    "doitgen",
    "azimint_hist",
    "icon_velocity_tendencies",
    "nbody",
    "floyd_warshall",
    "bellman_ford",
    "viterbi",
    "vadv",
    "banded_mmt",
    "stockham_fft",
    "contour_integral",
    "azimint_naive",
]


@pytest.mark.parametrize("kernel", FEATURE_KERNELS)
def test_dace_feature_kernels_desugared(kernel: str) -> None:
    kir, src = emit_(kernel)
    tree = ast.parse(src)  # must be valid Python
    progs = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and any("program" in ast.unparse(d) for d in n.decorator_list)
    ]
    assert progs, f"{kernel}: emitted no @dc.program at all"
    assert progs[-1].name == kir.kernel_name, f"{kernel}: the kernel program is not last: {[p.name for p in progs]}"
    helper_names = {h.kernel_name for h in kir.helpers}
    stray = [p.name for p in progs[:-1] if p.name not in helper_names]
    assert not stray, f"{kernel}: a program that is neither the kernel nor a kept helper: {stray}"
    params = {a.arg for a in progs[-1].args.args}
    assert not (params & {s.name for s in kir.symbols}), f"{kernel}: symbol leaked into the signature"
    for tok in ("np.add.at", "np.mgrid", "np.histogram", ".outer(", "np.ndarray("):
        assert tok not in src, f"{kernel}: unsupported intrinsic {tok!r} was not desugared for dace"
    if kernel.startswith("fft_"):
        assert "np.fft." in src, f"{kernel}: the transform was inlined into an O(N^2) loop DFT for dace"


@pytest.mark.parametrize(
    "body",
    [
        "    y[:] = np.fft.fft(x)\n    z[:] = np.fft.ifft(y)\n",
        "    z[:] = np.fft.ifftn(np.fft.fftn(x) * 4.0).real\n",
        "    return np.fft.fftn(x, axes=(0,))\n",
    ],
)
def test_dace_keeps_every_np_fft_call_for_its_library_node(body: str) -> None:
    from types import SimpleNamespace

    from hpcagent_bench.translators.numpyto_common.numpy_desugar import desugar_for_python_backend

    src = "def k(x, y, z):\n" + body
    arrays = dict.fromkeys(("x", "y", "z"), (("N",), "complex128"))
    kir = SimpleNamespace(
        kernel_name="k",
        input_args=list(arrays),
        arrays=[SimpleNamespace(name=name, shape=shape, dtype=dtype) for name, (shape, dtype) in arrays.items()],
        scalars=[],
    )
    kept = desugar_for_python_backend(src, kir, backend="dace")
    assert kept.count("np.fft.") == src.count("np.fft."), kept
    assert "np.fft" not in desugar_for_python_backend(src, kir, backend="numba")


def test_bare_empty_gets_the_precision_driven_dtype_dace_requires() -> None:
    out = transform(AnnotateEmptyDtype("dc_float"), "def k():\n    Q = np.empty((N, m + 1))\n")
    assert "Q = np.empty((N, m + 1), dtype=dc_float)" in out


def test_empty_with_an_explicit_dtype_is_left_alone() -> None:
    """A call that already names its dtype -- positional or keyword -- is untouched."""
    for stmt in ("Q = np.empty((n,), dtype=np.int64)", "Q = np.empty((n,), np.int64)"):
        src = f"def k():\n    {stmt}\n"
        out = transform(AnnotateEmptyDtype("dc_float"), src)
        assert "dc_float" not in out
        assert ast.dump(ast.parse(out)) == ast.dump(ast.parse(src))  # byte-for-byte unchanged


def transform(tf: ast.NodeTransformer, src: str) -> str:
    tree = tf.visit(ast.parse(src).body[0])
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


@pytest.mark.parametrize(
    ("src", "present", "absent", "used_complex"),
    [
        # A reference binds the precision globals at CALL time -- ``np_float = framework.np_float`` -- because a ``from
        # ... import np_float`` snapshots the value at first import and a process that runs fp64 then fp32 keeps the
        # first one.
        (
            "def k():\n"
            "    np_float = framework.np_float\n"
            "    np_complex = framework.np_complex\n"
            "    Z = np.zeros(3, dtype=np_complex)\n"
            "    return Z.astype(np_float)\n",
            ["dtype=dc_complex_float", "astype(dc_float)"],
            ["framework"],
            True,  # drives whether the generated module imports the complex global
        ),
        # The same statement written as one tuple assignment, which is how mandelbrot spells it.
        (
            "def k():\n    np_float, np_complex = framework.np_float, framework.np_complex\n    return np_float\n",
            ["return dc_float"],
            ["framework"],
            True,
        ),
        # Anti-vacuity: only a rebinding READ OFF THE MODULE is dropped.
        (
            "def k():\n    np_float = np.float32\n    return np_float\n",
            ["dc_float = np.float32", "return dc_float"],
            [],
            None,
        ),
    ],
    ids=["rebinding", "tuple-rebinding", "ordinary-assignment-renamed"],
)
def test_framework_dtype_rebinding_is_dropped_not_renamed(
    src: str, present: list[str], absent: list[str], used_complex: bool | None
) -> None:
    tf = RewriteFrameworkDtype()
    out = transform(tf, src)
    for text in present:
        assert text in out
    for text in absent:
        assert text not in out
    if used_complex is not None:
        assert tf.used_complex


def test_plan_size_promotion_transitive_ordered_with_reassign() -> None:
    src = "def k():\n    n = N\n    m = min(max_iter, n)\n    Q = np.zeros((n, m + 1))\n    m = k + 1\n"
    order, defs, reassigned = plan_size_promotion(ast.parse(src).body[0], {"N", "max_iter"})
    assert order == ["n", "m"]  # dependency order: n defined before m uses it
    assert defs == [("n", "N"), ("m", "min(max_iter, n)")]
    assert reassigned == {"m"}


def test_plan_size_promotion_refuses_non_symbolic_def() -> None:
    src = "def k():\n    m = A[0]\n    Q = np.zeros((m,))\n"
    assert plan_size_promotion(ast.parse(src).body[0], {"N"}) == ([], [], set())


def test_split_reassigned_size_routes_allocations_through_the_runtime_count_too() -> None:
    """numpy sizes an allocation by the size's CURRENT value."""
    src = (
        "def k():\n    m = min(max_iter, n)\n    Q = np.zeros((n, m + 1))\n"
        "    for k in range(m):\n        if x:\n            m = k + 1\n    y = Q[m - 1]\n"
    )
    out = transform(SplitReassignedSize({"m"}), src)
    assert "np.zeros((n, m_iter + 1))" in out  # allocation -> runtime count
    assert "range(m_iter)" in out  # loop bound -> runtime count
    assert "m_iter = k + 1" in out  # reassignment -> runtime count
    assert "Q[m_iter - 1]" in out  # index -> runtime count
    assert "m = min" not in out  # defining assignment dropped


def test_gmres_emits_promoted_symbols_ternary_and_split() -> None:
    src = emit_dace(kir_for("gmres", config="csr", do_lower=True))
    for sym in ("nnz", "N"):  # n inlined to N
        assert re.search(rf"^{sym} = dc\.symbol\('{sym}'", src, re.MULTILINE), f"{sym} not declared: {src}"
    assert "dc.symbol('max_iter'" not in src  # a pinned knob must not drift back into the symbols
    assert "__hpcagent_bench_symbol_defs__ = [('m', 'min(100, N)')]" in src  # recipe reads the constant
    assert "kk_iter = m" in src
    assert "kk_iter = k + 1" in src
    assert "np.zeros((N, m + 1), dtype=dc_float)" in src  # workspace sized by the never-rebound m
    assert "for k in range(m):" in src  # iteration bound is m, not the runtime count
    assert "y = np.zeros((N,), dtype=dc_float)" in src  # the Arnoldi vector keeps its own length
    ast.parse(src)  # emitted module is valid Python
    prog = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef))
    assert not any(isinstance(node, ast.IfExp) for node in ast.walk(prog))  # ternaries desugared


def test_the_dace_emit_does_not_pack_np_ix_grids_into_one_name() -> None:
    unused, src = emit_("ls3df_scf")
    assert "gx_gy_gz" not in src, src


def rewrites_to(transformer: ast.NodeTransformer, source: str, expected: str) -> tuple[bool, str]:
    """``source`` through ``transformer`` means the same as ``expected``."""
    got = ast.unparse(transformer.visit(ast.parse(source)))
    return ast.dump(ast.parse(got)) == ast.dump(ast.parse(expected)), got


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("0 <= oy < oh", "0 <= oy and oy < oh"),
        ("a < b <= c < d", "a < b and b <= c and c < d"),
        ("a < b", "a < b"),  # nothing to split
        # The split evaluates the middle operand TWICE where Python evaluates it once.
        ("0 <= f(i) < n", "0 <= f(i) < n"),
        ("0 <= a[i] < n", "0 <= a[i] < n"),
        ("0 <= i + 1 < n", "0 <= i + 1 < n"),
    ],
)
def test_a_chained_comparison_becomes_the_links_dace_can_take(source: str, expected: str) -> None:
    same, got = rewrites_to(DesugarChainedCompare(), source, expected)
    assert same, f"{source!r} -> {got!r}, wanted {expected!r}"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("bias.reshape(1, -1, 1, 1)", "bias.reshape(1, out_channels, 1, 1)"),
        # more than one spelled-out dim: the inferred extent is the size OVER their product
        ("x.reshape(2, -1)", "x.reshape(2, n * c * h * w // 2)"),
        # np.reshape carries the operand as its first argument instead
        ("np.reshape(bias, (1, -1, 1))", "np.reshape(bias, (1, out_channels, 1))"),
        # Two -1s are ambiguous in numpy too; a non-literal spelled-out dim makes the division symbolic-over-symbolic;
        # an unknown operand has no size to divide.
        ("bias.reshape(-1, -1)", "bias.reshape(-1, -1)"),
        ("bias.reshape(k, -1)", "bias.reshape(k, -1)"),
        ("unknown.reshape(1, -1)", "unknown.reshape(1, -1)"),
    ],
)
def test_an_inferred_reshape_extent_is_spelled_out(source: str, expected: str) -> None:
    """numpy reads -1 as "work it out from the size"; dace takes the shape literally and rejects a negative dimension."""
    shapes = {"bias": ["out_channels"], "x": ["n", "c", "h", "w"]}
    same, got = rewrites_to(ResolveInferredReshape(shapes), source, expected)
    assert same, f"{source!r} -> {got!r}, wanted {expected!r}"


def resolved(shapes: dict[str, list[str]], body: str) -> list[str]:
    return ast.unparse(ResolveShapeReads(shapes).visit(ast.parse(f"def k():\n    {body}\n"))).splitlines()[1:]


@pytest.mark.parametrize(
    ("shapes", "body", "expected_tail"),
    [
        # A reshape's -1 over an unsized source leaves the read intact.
        ({"y": ["n"]}, "x4 = np.reshape(x3, (b, -1)); d1 = x4.shape[1]", ["    d1 = x4.shape[1]"]),
        # netvlad: ``assignment = flat @ clusters`` is rank 2 and ``bn_running_mean`` is rank 1, so ``assignment -
        # bn_running_mean`` must not come out rank 1 with ``.shape[0]`` resolving to what is really axis 1's extent.
        (
            {"flat": ["E0", "feature_size"], "clusters": ["feature_size", "C"], "bn_running_mean": ["C"]},
            "assignment = flat @ clusters; a1 = assignment - bn_running_mean; e = np.exp(a1); "
            "d0 = e.shape[0]; d1 = e.shape[1]",
            ["    d0 = E0", "    d1 = C"],
        ),
        # The pin a shape check alone cannot make: with ``[N, K] @ [K, N]`` the bias's ``N`` IS axis 0's extent, so a
        # rank-dropping rule's answer for ``.shape[0]`` is right by accident and only the LOST axis 1 gives it away.
        (
            {"flat": ["N", "K"], "w": ["K", "N"], "bias": ["N"]},
            "y = flat @ w + bias; d0 = y.shape[0]; d1 = y.shape[1]",
            ["    d0 = N", "    d1 = N"],
        ),
        # A rank the emitter cannot establish stays unknown rather than borrowing the partner's: ``np.sum(q, axis=1)``
        # is not inferred, so nothing downstream of it is either.
        (
            {"q": ["B", "N", "C"], "bias": ["C"]},
            "a = np.sum(q, axis=1); b = a - bias; d0 = b.shape[0]",
            ["    d0 = b.shape[0]"],
        ),
        # netvlad's silent half: ``np.sum(...)[:, None, ...] * clusters2`` took ``clusters2``'s ``['1', F, C]``, so the
        # reduction loop ran ``range(1)`` -- batch 0's norm broadcast over every batch, wrong numbers with no
        # diagnostic.
        (
            {"q": ["B", "N", "C"], "clusters2": ["1", "F", "C"]},
            "a = np.sum(q, axis=1)[:, None, ...] * clusters2; v = a * a; d0 = v.shape[0]",
            ["    d0 = v.shape[0]"],
        ),
        # Square-ish pin for the same rule: with ``['1', C, C]`` against ``[B, C, C]`` every rank and every trailing
        # extent agrees, so only axis 0 separates the right answer from the wrong one.
        (
            {"clusters2": ["1", "C", "C"], "q": ["B", "C", "C"]},
            "v = clusters2 * q; d0 = v.shape[0]",
            ["    d0 = B"],
        ),
        # numpy aligns right, so a rank-3 grid against a rank-4 one contributes axis 1's extent even though the WIDEST
        # operand spells it ``1``.
        (
            {"zi": ["nlp", "1", "1"], "si": ["nlp", "1", "1", "1"]},
            "m = zi <= si; d0 = m.shape[0]; d1 = m.shape[1]; d2 = m.shape[2]; d3 = m.shape[3]",
            ["    d0 = nlp", "    d1 = nlp", "    d2 = 1", "    d3 = 1"],
        ),
        # numpy raises on two operands disagreeing on a non-1 axis, so there is no answer and the read stays intact.
        ({"a": ["M", "C"], "b": ["N", "C"]}, "v = a * b; d0 = v.shape[0]", ["    d0 = v.shape[0]"]),
        # ``lamax = int(la_max[task])`` is an integer, and leaving it rankless poisoned every extent derived from it --
        # cp2k_grid_integrate's whole index-grid chain hangs off one of these.
        (
            {"la_max": ["T"], "grid": ["N", "N"]},
            "lamax = int(la_max[0]); v = grid + lamax; d0 = v.shape[0]",
            ["    d0 = N"],
        ),
        # The rank-0 answer is conditional on every argument being rank 0; ``max`` over an array is not, and an invented
        # rank 0 would erase the extents of everything it reaches.
        ({"grid": ["N", "N"]}, "m = max(grid, 0); d0 = m.shape[0]", ["    d0 = m.shape[0]"]),
        # Poisoning on unknown makes rank-0 knowledge load-bearing: ``bn_running_var + bn_eps`` must keep the array's
        # extents, so a declared scalar is entered with an EMPTY shape rather than left unknown -- it broadcasts against
        # anything and contributes nothing.
        ({"v": ["N", "M"], "eps": []}, "s = np.sqrt(v + eps); d1 = s.shape[1]", ["    d1 = M"]),
        # mandelbrot1: ``N = np.zeros(C.shape)`` read as the rank-1 ``['C.shape']``, so ``N.shape[0]`` was rewritten to
        # a bare ``C.shape`` -- a TUPLE where the loop wanted an extent, which dace dies on inside its own AST handling
        # -- while ``N.shape[1]`` fell out of range and survived.
        (
            {"C": ["ydim", "xdim"]},
            "N = np.zeros(C.shape, dtype=np.int64); d0 = N.shape[0]; d1 = N.shape[1]",
            ["    d0 = ydim", "    d1 = xdim"],
        ),
        # The other half, and the same principle as the poison rule: a rank that cannot be established must refuse.
        ({}, "N = np.zeros(C.shape); d0 = N.shape[0]", ["    d0 = N.shape[0]"]),  # C's own rank is unknown
        ({"q": ["n"]}, "N = np.zeros(np.nonzero(q)); d0 = N.shape[0]", ["    d0 = N.shape[0]"]),  # not a scalar
        # Why ``@`` is excluded: a matmul CHANGES the extents, so it must forget rather than keep.
        ({"x": ["m", "k"], "w": ["k", "n"]}, "x = x @ w; d1 = x.shape[1]", ["    d1 = n"]),
        ({"x": ["m", "k"]}, "x = x @ w; d1 = x.shape[1]", ["    d1 = x.shape[1]"]),
        # The scan rewrite costs two transposes, so it fires only where dace would otherwise refuse: a last-axis scan
        # (however spelled) already lowers, and a rank the table does not have would need an invented permutation.
        ({"x": ["batch_size", "dim1"]}, "out[:] = np.cumsum(x, axis=1)", ["    out[:] = np.cumsum(x, axis=1)"]),
        ({"x": ["batch_size", "dim1"]}, "out[:] = np.cumsum(x, axis=-1)", ["    out[:] = np.cumsum(x, axis=-1)"]),
        ({}, "out[:] = np.cumsum(x, axis=0)", ["    out[:] = np.cumsum(x, axis=0)"]),
        ({"v": ["N"]}, "c = np.cumsum(v)", ["    c = np.cumsum(v)"]),  # a rank-1 operand has no inner axis to move
    ],
    ids=[
        "reshape-minus-one-over-an-unsized-source",
        "unknown-operand-lends-no-rank",
        "square-matmul-keeps-rank",
        "unknown-operand-stays-unknown",
        "broadcast-1-never-axis-0",
        "broadcast-1-loses-to-a-real-extent",
        "extent-from-the-shorter-operand",
        "disagreeing-operands-refused",
        "scalar-builtin-is-rank-0",
        "builtin-over-an-array-is-not-rank-0",
        "declared-scalar-decides-no-extent",
        "allocation-adopts-the-shape-argument-rank",
        "shape-argument-of-unknown-rank-attribute",
        "shape-argument-of-unknown-rank-call",
        "matmul-rebinding-forgets-nothing-known",
        "matmul-rebinding-with-an-unknown-operand",
        "scan-last-axis",
        "scan-negative-axis",
        "scan-unknown-rank",
        "scan-rank-1",
    ],
)
def test_resolve_shape_reads_merges_operand_shapes(
    shapes: dict[str, list[str]], body: str, expected_tail: list[str]
) -> None:
    assert resolved(shapes, body)[-len(expected_tail) :] == expected_tail


def where_filled(shapes: dict[str, list[str]], body: str) -> list[str]:
    return ast.unparse(BroadcastScalarWhere(shapes).visit(ast.parse(f"def k():\n    {body}\n"))).splitlines()[1:]


def test_where_of_two_scalar_parameters_gets_one_branch_broadcast_to_the_condition() -> None:
    shapes = {"a": ["N"], "b": ["N"], "match_score": [], "mismatch_penalty": []}
    body = "sub = np.where(a[:, None] == b[None, :], match_score, mismatch_penalty)"
    assert where_filled(shapes, body)[-1] == (
        "    sub = np.where(a[:, None] == b[None, :], np.full((N, N), match_score), mismatch_penalty)"
    )


# Refusal classes the re-sweep pinned.


def test_a_bare_alias_rebound_inside_a_loop_is_copied_rather_than_left_a_view() -> None:
    src = (
        "def k(a, out):\n"
        "    b = a.reshape((6, 4))\n"
        "    x = b\n"
        "    y = x * 0.5\n"
        "    for it in range(3):\n"
        "        ynew = y * 2.0 - x\n"
        "        x, y = y, ynew\n"
        "    out[:] = x\n"
    )
    fn = SplitTupleAssign().visit(ast.parse(src).body[0])
    ast.fix_missing_locations(fn)
    copy_view_bindings(fn, mixed_view_names(fn))
    copy_view_bindings(fn, version_rebound_views(fn))
    version_rebound_names(fn, value_binding)
    rewritten = ast.unparse(fn)
    outputs = []
    for text in (src, rewritten):
        scope = {"np": np}
        run_source(text, scope)
        out = np.zeros((6, 4))
        scope["k"](np.arange(24, dtype=np.float64), out)
        outputs.append(out)
    assert np.array_equal(*outputs), rewritten
    bindings = [line.strip() for line in rewritten.splitlines() if line.strip().startswith("x = ")]
    assert len(bindings) == 2, rewritten
    assert all(b.startswith("x = np.copy(") for b in bindings), rewritten


def test_a_reshape_rebound_inside_a_loop_is_copied_rather_than_left_a_view() -> None:
    """convolutional_vision_transformer binds ``tokens = np.reshape(stacked, ..)`` before its layer loop and rebinds
    ``tokens`` to each layer's output."""
    src = (
        "def k(a, out):\n"
        "    stacked = np.zeros((2, 3, 4))\n"
        "    stacked[:, 0, :] = a\n"
        "    tokens = np.reshape(stacked, (6, 4))\n"
        "    for it in range(3):\n"
        "        tokens = tokens * 2.0 + 1.0\n"
        "    res = tokens.reshape((2, 12))\n"
        "    res = res.reshape((24,))\n"
        "    out[:] = res\n"
    )
    fn = ast.parse(src).body[0]
    assert isinstance(fn, ast.FunctionDef)
    copy_view_bindings(fn, mixed_view_names(fn))
    rewritten = ast.unparse(fn)
    assert "tokens = np.copy(np.reshape(stacked, (6, 4)))" in rewritten, rewritten
    assert "res = res.reshape((24,))" in rewritten, rewritten
    outputs = []
    for text in (src, rewritten):
        scope = {"np": np}
        run_source(text, scope)
        out = np.zeros(24)
        scope["k"](np.arange(8, dtype=np.float64).reshape(2, 4), out)
        outputs.append(out)
    assert np.array_equal(*outputs), rewritten


def test_swapaxes_becomes_the_transpose_dace_does_have() -> None:
    """netvlad: dace has no ``swapaxes`` and refuses the callback's return value."""
    shapes = {"a": ["B", "N", "C"]}
    assert resolved(shapes, "v = np.swapaxes(a, 1, 2)") == ["    v = np.transpose(a, (0, 2, 1))"]
    # a rank the table does not have is left for dace to refuse rather than given an invented one
    assert resolved({}, "v = np.swapaxes(a, 1, 2)") == ["    v = np.swapaxes(a, 1, 2)"]


def einsum_(src: str) -> str:
    """Run ``DesugarContractionFreeEinsum`` over one expression and unparse the result."""
    return ast.unparse(ast.fix_missing_locations(DesugarContractionFreeEinsum().visit(ast.parse(src, mode="eval"))))


def test_an_einsum_that_actually_contracts_keeps_its_einsum() -> None:
    for spec, args in (
        ("eik,ek->ei", "hourgam, vd"),  # sums k
        ("ei,eik->ek", "hxx, hourgam"),  # sums i
        ("ij,jk->ik", "a, b"),  # an ordinary gemm
        ("ngidhw,gio->ngodhw", "x, w"),  # conv_transposed_3d, sums i
        ("ii,k->ik", "a, b"),  # a diagonal, not a product
        ("ei,ek->ike", "a, b"),  # axes reach the output out of order
    ):
        src = f"np.einsum('{spec}', {args})"
        assert einsum_(src) == src, spec
    # An implicit output, a third operand, and ``out=`` each change what the call means.
    for src in (
        "np.einsum('ei,ek', a, b)",
        "np.einsum('ei,ek,em->eikm', a, b, c)",
        "np.einsum('ei,ek->eik', a, b, out=z)",
    ):
        assert einsum_(src) == src, src


def test_a_chained_literal_is_repeated_at_each_target_not_routed_through_a_temp() -> None:
    """``s0 = s1 = 0.0`` through a temp gives all eleven accumulators ONE container, so the reduction over-counts by the
    unroll factor."""
    fn = ast.parse("def k():\n    s0 = s1 = s2 = 0.0\n")
    out = ast.unparse(ast.fix_missing_locations(dace_chained_assign_split().visit(fn)))
    assert "__hpcagent_bench_chain" not in out
    assert out.splitlines()[1:] == ["    s0 = 0.0", "    s1 = 0.0", "    s2 = 0.0"]


def test_an_int_scalar_nothing_stores_a_float_into_keeps_its_int_seed() -> None:
    """A loop counter must stay integer: widening every int seed would make an index a float."""
    fn = ast.parse("def k():\n    i = 0\n    while i < N:\n        i = i + 1\n")
    widen_int_seeds(fn, float_names(fn, set()), set())
    assert "    i = 0" in ast.unparse(ast.fix_missing_locations(fn)).splitlines()


# Arguments named after a sympy callable


# Rebound view names


def rebound(src: str) -> str:
    """``src`` through the view-rebinding passes, in pipeline order."""
    fn = ast.parse(src).body[0]
    copy_view_bindings(fn, mixed_view_names(fn))
    copy_view_bindings(fn, version_rebound_views(fn))
    return ast.unparse(fn)


def test_a_view_name_rebound_to_another_view_gets_a_name_per_binding() -> None:
    straight = rebound(
        "def k(a, out):\n"
        "    for jk in range(4):\n"
        "        col = a[jk, :]\n"
        "        out[jk, :] = col * 2.0\n"
        "        col = a[jk, :]\n"
        "        out[jk, :] = out[jk, :] + col\n"
    )
    assert "col__v2 = a[jk, :]" in straight
    assert "out[jk, :] = out[jk, :] + col__v2" in straight
    assert "out[jk, :] = col * 2.0" in straight  # the FIRST region keeps the original name

    # Sibling blocks: the second loop is a live range of its own (velocity_tendencies).
    siblings = rebound(
        "def k(a, out):\n"
        "    for jk in range(4):\n"
        "        we = a[jk, :]\n"
        "        out[jk, :] = we\n"
        "    for jk in range(4):\n"
        "        we = a[jk, :]\n"
        "        out[jk, :] = we * 3.0\n"
    )
    assert "we__v2 = a[jk, :]" in siblings
    assert "out[jk, :] = we__v2 * 3.0" in siblings


def test_a_rebinding_that_reads_the_previous_binding_versions_both_sides() -> None:
    src = rebound("def k(a, out):\n    e = a[:, 0::2]\n    e = e[1:, :]\n    out[:] = e\n")
    assert "e__v2 = e[1:, :]" in src
    assert "out[:] = e__v2" in src


def test_a_view_name_also_bound_to_a_value_is_copied_instead_of_versioned() -> None:
    src = rebound(
        "def k(a, out):\n"
        "    horiz = a[:, 0]\n"
        "    for d in range(1, 3):\n"
        "        horiz = np.maximum(horiz, a[:, d])\n"
        "    out[:] = horiz\n"
    )
    assert "horiz = np.copy(a[:, 0])" in src
    assert "horiz__v2" not in src  # the copy settles it; there is no second name


def test_a_view_rebound_to_a_value_before_a_loop_carried_update_gets_a_name_per_live_range() -> None:
    """ls3df_scf binds ``v = psi_frag[f][..., 0]``, normalizes it as ``v = v / norm`` and advances it in the loop as
    ``v_prev, v = v, w / beta``."""
    src = (
        "def k(a, out):\n"
        "    v = a[1:3, :][:, 0:4]\n"
        "    v = v / 2.0\n"
        "    v_prev = np.zeros_like(v)\n"
        "    for it in range(3):\n"
        "        w = v * 3.0 - v_prev\n"
        "        v_prev, v = v, w / 4.0\n"
        "    out[:] = v\n"
    )
    fn = SplitTupleAssign().visit(ast.parse(src).body[0])
    ast.fix_missing_locations(fn)
    copy_view_bindings(fn, mixed_view_names(fn))
    copy_view_bindings(fn, version_rebound_views(fn))
    version_rebound_names(fn, value_binding)
    rewritten = ast.unparse(fn)
    outputs = []
    for text in (src, rewritten):
        scope = {"np": np}
        run_source(text, scope)
        out = np.zeros((2, 4))
        scope["k"](np.arange(24, dtype=np.float64).reshape(6, 4), out)
        outputs.append(out)
    assert np.array_equal(*outputs), rewritten
    bindings = [line.strip() for line in rewritten.splitlines() if line.strip().startswith("v = ")]
    assert bindings == ["v = a[1:3, :][:, 0:4]"], rewritten
    assert "out[:] = v__v2" in rewritten, rewritten

    # tsvc_2_vsumr's ``s = 0.0`` and mg_vcycle's ``edge = N`` bind no View: dace rebinds those as they are.
    value_fn = ast.parse(
        "def k(a, out, n):\n    s = n\n    s = 1.0\n    for i in range(4):\n        s = s + a[i]\n    out[0] = s\n"
    ).body[0]
    version_rebound_names(value_fn, value_binding)
    assert "__v2" not in ast.unparse(value_fn), ast.unparse(value_fn)


def test_a_view_written_through_is_left_alone() -> None:
    """A copy no longer reaches the base array, so ``buf[:] = ..`` must keep its view."""
    src = rebound(
        "def k(a, out):\n    buf = a[0:2, :]\n    buf[:] = 1.0\n    buf = np.zeros_like(buf)\n    out[:] = buf\n"
    )
    assert "np.copy" not in src
    assert "buf = a[0:2, :]" in src


def agrees_with_numpy(src: str) -> str:
    """The rewrite of ``src``, after checking both spellings compute the same thing under numpy."""
    rewritten = rebound(src)
    outputs = []
    for text in (src, rewritten):
        scope = {"np": np}
        run_source(text, scope)
        a = np.arange(24, dtype=np.float64).reshape(6, 4)
        out = np.zeros((2, 4))
        scope["k"](a, out)
        outputs.append(out)
    assert np.array_equal(*outputs), f"{src}\n=>\n{rewritten}"
    return rewritten


def test_a_binding_that_needs_a_phi_is_copied_instead_of_versioned() -> None:
    conditional = rebound(
        "def k(a, out, c):\n    if c:\n        col = a[0:2, :]\n    else:\n        col = a[2:4, :]\n    out[:] = col\n"
    )
    assert conditional.count("np.copy") == 2
    assert "__v2" not in conditional


def value_versioned(src: str) -> str:
    """``src`` through the computed-value versioning, after checking numpy agrees on both."""
    fn = ast.parse(src).body[0]
    version_rebound_names(fn, value_binding)
    rewritten = ast.unparse(fn)
    outputs = []
    for text in (src, rewritten):
        scope = {"np": np}
        run_source(text, scope)
        out = np.zeros((2, 4))
        scope["k"](np.arange(24, dtype=np.float64).reshape(6, 4), out)
        outputs.append(out)
    assert np.array_equal(*outputs), f"{src}\n=>\n{rewritten}"
    return rewritten


def test_a_binding_nested_inside_another_binding_extent_is_declined() -> None:
    src = value_versioned(
        "def k(a, out):\n"
        "    m_iter = 1\n"
        "    for i in range(4):\n"
        "        if a[i, 0] > 0.0:\n"
        "            m_iter = i + 1\n"
        "    out[0, 0] = m_iter\n"
    )
    assert "__v2" not in src  # declined outright
    assert "m_iter = i + 1" in src  # ... and the advance still writes the name the read sees


def test_bindings_in_sibling_branch_setups_are_still_versioned() -> None:
    src = value_versioned(
        "def k(a, out):\n"
        "    if a[0, 0] > 0.0:\n"
        "        cum = a[0, :] * 2.0\n"
        "        out[0, :] = cum\n"
        "    else:\n"
        "        cum = a[1, :] * 3.0\n"
        "        out[0, :] = cum\n"
    )
    assert "cum__v2 = a[1, :] * 3.0" in src
    assert "out[0, :] = cum__v2" in src

    # The same hazard through a loop: after the loop ``col`` is the loop's binding, not the outer one.
    nested = agrees_with_numpy(
        "def k(a, out):\n"
        "    col = a[0:2, :]\n"
        "    for jk in range(4):\n"
        "        col = a[jk:jk + 2, :]\n"
        "        out[:] = col\n"
        "    out[:] = col\n"
    )
    assert nested.count("np.copy") == 2
    assert "__v2" not in nested

    # And loop-carried the other way: the read at the top of the body sees the PREVIOUS iteration.
    carried = agrees_with_numpy(
        "def k(a, out):\n"
        "    col = a[0:2, :]\n"
        "    for jk in range(4):\n"
        "        out[:] = out + col\n"
        "        col = a[jk:jk + 2, :]\n"
        "        out[:] = out + col\n"
    )
    assert carried.count("np.copy") == 2
    assert "__v2" not in carried


def test_a_binding_nested_in_a_loop_that_alone_reaches_its_reads_gets_its_own_name() -> None:
    """cegterg binds ``psi_k = psi[:kdim, :nbase]`` before its loop and again in branch setups inside it, after
    ``nbase`` grows."""
    src = agrees_with_numpy(
        "def k(a, out):\n"
        "    n = 2\n"
        "    col = a[:, :n]\n"
        "    out[0, :n] = col[0, :]\n"
        "    for it in range(2):\n"
        "        n = n + 1\n"
        "        if it == 0:\n"
        "            col = a[:, :n]\n"
        "            out[1, :n] = col[1, :]\n"
        "        else:\n"
        "            col = a[:, :n]\n"
        "            out[1, :n] = out[1, :n] + col[2, :]\n"
    )
    assert "np.copy" not in src, src
    assert "out[0, :n] = col[0, :]" in src, src
    assert "col__v2 = a[:, :n]" in src, src
    assert "out[1, :n] = col__v2[1, :]" in src, src
    assert "col__v3 = a[:, :n]" in src, src
    assert "out[1, :n] = out[1, :n] + col__v3[2, :]" in src, src


def test_two_identical_allocations_keep_one_name() -> None:
    """dace already accepts a re-allocation of the same shape, so a second name would buy a second buffer and nothing
    else."""
    fn = ast.parse(
        "def k(out):\n    acc = np.zeros(4)\n    acc[0] = 1.0\n    acc = np.zeros(4)\n    out[:] = acc\n"
    ).body[0]
    version_reallocations(fn)
    assert "__v2" not in ast.unparse(fn)


def test_a_scalar_index_binding_is_not_a_view() -> None:
    src = rebound(
        "def k(a, out):\n"
        "    for i in range(4):\n"
        "        x = a[i, 0]\n"
        "        out[i] = x\n"
        "        x = a[i, 1]\n"
        "        out[i] = out[i] + x\n"
    )
    assert "__v2" not in src
    assert "np.copy" not in src


def scattered(src: str, ranks: dict) -> str:
    """``src`` through the point-wise fancy-write lowering."""
    fn = ast.parse(src).body[0]
    out = PointwiseScatterToLoop({**ranks, **loop_target_ranks(fn)}).visit(fn)
    ast.fix_missing_locations(out)
    return ast.unparse(out)


@pytest.mark.parametrize(
    ("src", "bound", "unchanged"),
    [
        (
            "def k(npw, ck0):\n    n = int(np.asarray(npw).reshape(-1)[ck0])\n",
            ["np.asarray(npw)", ".reshape(-1)"],
            False,
        ),
        # A dotted-Name receiver is already resolvable and must be left alone.
        ("def k(x):\n    y = np.linalg.norm(x)\n", [], False),
        # The while test is re-evaluated per iteration; hoisting it before the loop would freeze the first value.
        ("def k(a):\n    while a.copy().sum() > 0.0:\n        a[0] = a[0] - 1.0\n", [], True),
    ],
    ids=["call-receiver", "dotted-name", "while-test"],
)
def test_a_method_call_receiver_that_is_not_a_name_is_bound_first(src: str, bound: list[str], unchanged: bool) -> None:
    out = transform(BindMethodReceiver(), src)
    if bound:
        assert f"__hpcagent_bench_recv0 = {bound[0]}" in out
        assert f"__hpcagent_bench_recv0{bound[1]}" in out
    else:
        assert "__hpcagent_bench_recv" not in out
    if unchanged:
        assert ast.dump(ast.parse(out)) == ast.dump(ast.parse(src))


def test_asarray_of_an_array_is_dropped_but_a_conversion_is_kept() -> None:
    out = transform(DropIdentityAsarray({"g2kin": 2}), "def k(g2kin, n):\n    x = np.asarray(g2kin)[:n, 0]\n")
    assert "np.asarray" not in out
    assert "x = g2kin[:n, 0]" in out
    # A dtype argument makes it a CONVERSION, and an operand of unknown rank may not be an array.
    kept = transform(
        DropIdentityAsarray({"g2kin": 2}),
        "def k(g2kin, lst):\n    a = np.asarray(g2kin, dtype=np.int64)\n    b = np.asarray(lst)\n",
    )
    assert kept.count("np.asarray") == 2


@pytest.mark.parametrize(
    ("producer", "made", "observed_again"),
    [
        # vexx_k's ``rhocg = out.reshape((nrxxs,), order='F')`` is written by ``rhocg[nl0] += ...``; dace materializes
        # that reshape and refuses the store.
        ("np.zeros((2, 3))\n    out[:, :] = x", lambda x: x.copy(), True),
        # vexx_k's ``fwfft`` inlines to ``out = np.fft.fftn(...)``.
        ("np.fft.fftn(x, axes=(0, 1))", lambda x: np.fft.fftn(x, axes=(0, 1)), False),
    ],
    ids=["zeros", "fft-result"],
)
def test_a_store_through_a_reshaped_name_never_writes_through_a_view_dace_cannot_express(
    producer: str, made: Callable[[np.ndarray], np.ndarray], observed_again: bool
) -> None:
    src = (
        "def k(x, idx, v):\n"
        f"    out = {producer}\n"
        "    flat = out.reshape((6,), order='F')\n"
        "    flat[idx] += v\n"
        "    return flat\n"
    )
    program = transform(MaterializeWrittenReshape(), src)
    assert "flat = np.copy(out.reshape((6,), order='F'))" in program, program
    scope = {"np": np}
    run_source(program, scope)
    x, idx, v = np.arange(6.0).reshape(2, 3), np.array([0, 4]), np.array([10.0, 20.0])
    want = made(x).reshape((6,), order="F")
    want[idx] += v
    assert np.array_equal(scope["k"](x, idx, v), want)
    if observed_again:
        observed = src.replace("    return flat\n", "    return (flat, out)\n")
        assert "np.copy" not in transform(MaterializeWrittenReshape(), observed)


def test_a_minus_one_flatten_keeps_its_order_when_it_becomes_ravel() -> None:
    """``reshape((-1,), order='F')`` became a plain ``ravel()``, which reads C order: vexx_k's FFT output came back
    permuted, and nothing refused it."""
    src = "def k(x):\n    a = x.reshape((-1,), order='F')\n    b = np.reshape(x, -1, order='F')\n    return (a, b)\n"
    out = transform(NormalizeReshape(), src)
    assert out.count("reshape") == 0, out
    scope = {"np": np}
    run_source(out, scope)
    x = np.arange(24.0).reshape(2, 3, 4)
    got_a, got_b = scope["k"](x)
    want = x.reshape((-1,), order="F")
    assert np.array_equal(got_a, want), out
    assert np.array_equal(got_b, want), out


def test_a_ternary_between_a_real_and_a_complex_array_binds_both_branches_at_their_joined_dtype() -> None:
    src = "def k(d, g):\n    y = np.where(np.abs(d) > 1.0, np.real(d) if g else d, 0.0)\n    return y\n"
    program = transform(DesugarTernary({"d": "complex"}, {"d": 1}), src)
    assert "np.real(d).astype(d.dtype)" in program, program
    scope = {"np": np}
    run_source(program, scope)
    d = np.array([0.5 + 2.0j, -3.0 + 1.0j, 2.0 - 0.5j])
    for g in (True, False):
        assert np.array_equal(scope["k"](d, g), np.where(np.abs(d) > 1.0, d.real if g else d, 0.0)), g
    # Scalars rebind freely in dace, so a scalar ternary keeps each branch as written.
    scalar = transform(
        DesugarTernary({"a": "int", "b": "float"}, {"a": 0, "b": 0}), "def k(a, b, c):\n    y = a if c else b\n"
    )
    assert "astype" not in scalar, scalar


def test_a_desugar_failure_names_the_kernel_and_the_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """lulesh lost its whole desugar to one wrong einsum rank and nothing said so."""
    from hpcagent_bench.translators.numpyto_c.dace import render

    def refuse(*args: object, **kwargs: object) -> str:
        raise ValueError("probe refusal")

    monkeypatch.setattr(render, "desugar_for_python_backend", refuse)
    kir = kir_for("crc16")
    with pytest.raises(ValueError, match=rf"dace desugar of {kir.kernel_name} .* failed: ValueError: probe refusal"):
        emit_dace(kir)


def test_a_point_wise_fancy_write_becomes_a_loop_that_numpy_agrees_with() -> None:
    src = "def k(lap, idx, m, w):\n    lap[idx, idx] = -2.5\n    lap[idx, (idx + m) % 8] += w\n"
    out = scattered(src, {"lap": 2, "idx": 1, "m": 0, "w": 0})
    assert "for __hpcagent_bench_scatter0_i in range(idx.shape[0]):" in out
    assert "lap[idx[__hpcagent_bench_scatter0_i], idx[__hpcagent_bench_scatter0_i]] = -2.5" in out
    # The compound index is bound ONCE, before the loop: numpy evaluates it before the store.
    assert "__hpcagent_bench_scatter1_x1 = (idx + m) % 8" in out
    scope_src, scope_out = {"np": np}, {"np": np}
    run_source(src, scope_src)
    run_source(out, scope_out)
    a, b = np.zeros((8, 8)), np.zeros((8, 8))
    scope_src["k"](a, np.arange(8), 3, 1.6)
    scope_out["k"](b, np.arange(8), 3, 1.6)
    assert np.array_equal(a, b)


def test_a_basic_index_and_a_grid_rhs_are_not_lowered_as_a_zip() -> None:
    """Only the point-wise write is a zip."""
    sliced = "def k(a, idx, w):\n    a[idx, :] = w\n"
    assert ast.dump(ast.parse(scattered(sliced, {"a": 2, "idx": 1, "w": 0}))) == ast.dump(ast.parse(sliced))
    scalar_only = "def k(a, i, j, w):\n    a[i, j] = w\n"
    assert ast.dump(ast.parse(scattered(scalar_only, {"a": 2, "i": 0, "j": 0, "w": 0}))) == ast.dump(
        ast.parse(scalar_only)
    )
    unknown_rhs = "def k(a, i, j, v):\n    a[i, j] = v\n"
    assert ast.dump(ast.parse(scattered(unknown_rhs, {"a": 2, "i": 1, "j": 1}))) == ast.dump(ast.parse(unknown_rhs))


@pytest.mark.parametrize("short", ["bicgstab", "cg", "gmres", "minres", "spmm"])
def test_a_logical_sparse_matrix_is_lowered_onto_its_own_buffers(short: str) -> None:
    src = emit_dace(kir_for(short))
    prog = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef))
    names = {n.id for n in ast.walk(prog) if isinstance(n, ast.Name)}
    assert "A" not in names, f"{short} still spells the logical matrix"
    assert "A_indptr" in src
    assert "A_indices" in src
    assert "A_data" in src


@pytest.mark.parametrize("short", ["dwt2d", "dwt2d_daubechies"])
def test_the_wavelet_lattice_spells_both_halves_off_one_pair_count(short: str) -> None:
    """``b[:, 0::2]`` and ``b[:, 1::2]`` have extents ceil(s/2) and ceil((s-1)/2)."""
    src = emit_dace(kir_for(short))
    prog = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef))
    strided = [n for n in ast.walk(prog) if isinstance(n, ast.Slice) and n.step is not None]
    assert strided, f"{short} lost its lattice slices"
    assert all(n.upper is not None for n in strided), f"{short} has an open-ended strided slice again"


def test_a_builtin_used_as_a_dtype_is_spelled_the_way_dace_accepts() -> None:
    """numpy reads ``dtype=bool`` as its default of that kind."""
    out = transform(
        RewriteBuiltinDtype("dc_float"),
        "def k(n):\n"
        "    ok = np.zeros(n, dtype=bool)\n"
        "    ct = np.zeros(n, dtype=int)\n"
        "    v = np.zeros(n, dtype=float)\n",
    )
    assert "dtype=np.bool_" in out
    assert "dtype=np.int64" in out
    assert "dtype=dc_float" in out, "a builtin float must follow the kernel's precision, not pin fp64"
    # A dtype that is already a numpy/dace typeclass is left alone.
    kept = "def k(n):\n    a = np.zeros(n, dtype=np.int32)\n"
    assert ast.dump(ast.parse(transform(RewriteBuiltinDtype("dc_float"), kept))) == ast.dump(ast.parse(kept))


def test_scalar_used_only_as_a_body_extent_is_promoted_to_a_symbol() -> None:
    kir, src = emit_("icon_velocity_tendencies")
    progs = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and any("program" in ast.unparse(d) for d in n.decorator_list)
    ]
    # The KERNEL program is last; a kept helper gets its own above it.
    assert progs, [p.name for p in progs]
    assert progs[-1].name == kir.kernel_name, [p.name for p in progs]
    params = {a.arg for a in progs[-1].args.args}
    assert "nlevp1" not in params, "extent-valued scalar is still a program parameter"
    assert "dc.symbol" in src, "nlevp1 is not declared a dc.symbol"
    assert "'nlevp1'" in src, "nlevp1 is not declared a dc.symbol"
    # It has to be the SAME symbol the body extent reads, not a second name for the extent.
    assert "nlevp1" in src.split("def ", 1)[1], "the promoted symbol is never used in the body"
    # A rebound name must NOT be promoted -- a dc.symbol is immutable, so that would be a program dace rejects rather
    # than the one the kernel wrote.
    reassigned = {
        n.targets[0].id
        for n in ast.walk(progs[0])
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
    }
    declared = {s.name for s in kir.symbols} | {"nlevp1"}
    assert not (reassigned & declared), f"symbols are assigned in the body: {sorted(reassigned & declared)}"


def kernel_program(src: str, kernel_name: str) -> ast.FunctionDef:
    """The emitted ``@dc.program`` for the kernel itself; kept helpers render above it."""
    progs = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and any("program" in ast.unparse(d) for d in n.decorator_list)
    ]
    assert progs, [p.name for p in progs]
    assert progs[-1].name == kernel_name, [p.name for p in progs]
    return progs[-1]


def test_lenet_fc1_contraction_extent_matches_the_declared_weight_shape() -> None:
    """The extent lenet reshapes to and fc1w's declared row count are ONE value, so dace can prove the fc1 matmul
    contracts over one extent."""
    pytest.importorskip("dace")
    from dace import symbolic

    kir, src = emit_("lenet")
    program = kernel_program(src, kir.kernel_name)
    fc1w = next(a for a in program.args.args if a.arg == "fc1w")
    declared = ast.unparse(fc1w.annotation.slice.elts[0]).replace("dc.symbolic.", "")
    reshapes = [
        n
        for n in ast.walk(program)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "reshape"
        and isinstance(n.args[1], ast.Tuple)
        and len(n.args[1].elts) == 2
    ]
    assert len(reshapes) == 1, [ast.unparse(n) for n in reshapes]
    flattened = ast.unparse(reshapes[0].args[1].elts[1])
    left = symbolic.pystr_to_symbolic(declared_extent(flattened).replace("dc.symbolic.", ""))
    right = symbolic.pystr_to_symbolic(declared)
    assert symbolic.equal(*symbolic.equalize_symbols_across(left, right)) is True, f"{left} != {right}"


def lowered(src: str, ranks: dict, complex_arrays: set = frozenset()) -> str:
    """``src`` through the callback-elimination pass."""
    fn = ast.parse(src).body[0]
    out = LowerCallsDaceCannotReplace(ranks, set(complex_arrays)).visit(fn)
    ast.fix_missing_locations(out)
    return ast.unparse(out)


def run_lowered(src: str, ranks: dict, complex_arrays: set = frozenset(), **binds: object) -> object:
    """Execute the lowered body and hand back what it bound to ``__probe__``."""
    fn = ast.parse(lowered(src, ranks, complex_arrays)).body[0]
    fn.body.append(ast.parse("return __probe__").body[0])
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    scope = {"np": np}
    run_source(module, scope, "<lowered>")
    return scope["k"](**binds)


def test_take_gathers_on_the_axis_it_was_given() -> None:
    """``np.take`` has no dace replacement, but the subscript it means does: dace lowers an index-array gather already."""
    ranks = {"a": 3, "i": 1, "v": 1}
    assert "a[:, i]" in lowered("def k(a, i):\n    y = np.take(a, i, axis=1)\n", ranks)
    assert "a[:, :, i]" in lowered("def k(a, i):\n    y = np.take(a, i, axis=2)\n", ranks)
    # Rank 1 is the one case where an absent axis means the same subscript: there is nothing to flatten.
    assert "v[i]" in lowered("def k(v, i):\n    y = np.take(v, i)\n", ranks)
    assert "np.take(a, i)" in lowered("def k(a, i):\n    y = np.take(a, i)\n", ranks)
    # A non-constant axis is not resolvable to a subscript either.
    assert "np.take(a, i, axis=ax)" in lowered("def k(a, i, ax):\n    y = np.take(a, i, axis=ax)\n", ranks)


def test_scatter_add_accumulates_every_repeat_of_an_index() -> None:
    """``np.add.at`` exists precisely BECAUSE ``a[idx] += v`` drops repeats: numpy's fancy-index write stores each
    position once, so the last write wins."""
    src = "def k(a, idx, v):\n    np.add.at(a, idx, v)\n    __probe__ = a\n"
    out = lowered(src, {"a": 1, "idx": 2, "v": 2})
    assert "for __scatter0_0 in range(idx.shape[0]):" in out
    assert "for __scatter0_1 in range(idx.shape[1]):" in out
    assert "a[idx[__scatter0_0, __scatter0_1]] += v[__scatter0_0, __scatter0_1]" in out
    a, idx = np.zeros(3), np.array([[0, 1], [0, 2]])
    v = np.array([[1.0, 2.0], [4.0, 8.0]])
    got = run_lowered(src, {"a": 1, "idx": 2, "v": 2}, a=a, idx=idx, v=v)
    want = np.zeros(3)
    np.add.at(want, idx, v)
    assert np.array_equal(got, want), f"repeats were dropped: {got}"
    assert got[0] == 5.0, f"repeats were dropped: {got}"


def test_searchsorted_is_a_binary_search_and_keeps_the_side_it_was_given() -> None:
    ranks = {"t": 1, "v": 1}
    left = lowered("def k(t, v):\n    y = np.searchsorted(t, v)\n", ranks)
    assert "while __bisect0_lo < __bisect0_hi:" in left
    assert "__bisect0_mid = (__bisect0_lo + __bisect0_hi) // 2" in left
    assert "if t[__bisect0_mid] < v[__bisect0_i]:" in left
    right = lowered("def k(t, v):\n    y = np.searchsorted(t, v, side='right')\n", ranks)
    assert "if t[__bisect0_mid] <= v[__bisect0_i]:" in right
    src = "def k(t, v):\n    __probe__ = np.searchsorted(t, v, side=%r)\n"
    t = np.array([0.0, 1.0, 1.0, 2.0, 4.0])
    v = np.array([-1.0, 0.0, 1.0, 1.5, 4.0, 9.0])
    for side in ("left", "right"):
        got = run_lowered(src % side, ranks, t=t, v=v)
        assert np.array_equal(got, np.searchsorted(t, v, side=side)), f"side={side}: {got}"


def test_a_norm_of_a_complex_operand_keeps_the_conjugate() -> None:
    """``np.linalg.norm`` with neither ord nor axis is the 2-norm of the flattened operand at ANY rank."""
    assert "np.sqrt(np.dot(v, v))" in lowered("def k(v):\n    y = np.linalg.norm(v)\n", {"v": 1})
    assert "np.sqrt(np.sum(np.abs(v) ** 2))" in lowered("def k(v):\n    y = np.linalg.norm(v)\n", {"v": 1}, {"v"})
    # Higher rank still flattens, so the lowering holds -- it just cannot go through Dot.
    assert "np.sqrt(np.sum(np.abs(a) ** 2))" in lowered("def k(a):\n    y = np.linalg.norm(a)\n", {"a": 3})
    # An ord or an axis asks for a DIFFERENT quantity; guessing one is a wrong number.
    for call in ("np.linalg.norm(v, ord=1)", "np.linalg.norm(a, axis=0)"):
        assert call in lowered(f"def k(v, a):\n    y = {call}\n", {"v": 1, "a": 3})
    z = np.array([3.0 + 4.0j, 0.0 - 5.0j])
    got = run_lowered("def k(z):\n    __probe__ = np.linalg.norm(z)\n", {"z": 1}, {"z"}, z=z)
    assert np.isclose(got, np.linalg.norm(z))
    assert np.isclose(got, np.sqrt(50.0))


def test_fftfreq_gives_the_second_half_of_the_ladder_its_negative_sign() -> None:
    """``fftfreq`` is a frequency ladder, not a transform, and its content is that bin ``k`` past the midpoint stands
    for ``k - n``."""
    out = lowered("def k(n, d):\n    y = np.fft.fftfreq(n, d)\n", {})
    assert "__fftfreq_k0 = np.arange(n)" in out
    assert "np.where(__fftfreq_k0 < (n + 1) // 2, __fftfreq_k0, __fftfreq_k0 - n) / (n * d)" in out
    for n, d in ((8, 1.0), (5, 0.25), (1, 2.0)):
        got = run_lowered("def k(n, d):\n    __probe__ = np.fft.fftfreq(n, d)\n", {}, n=n, d=d)
        assert np.allclose(got, np.fft.fftfreq(n, d)), f"n={n} d={d}: {got}"
    # An absent spacing is 1.0, numpy's default -- not a dropped divisor.
    assert np.allclose(run_lowered("def k(n):\n    __probe__ = np.fft.fftfreq(n)\n", {}, n=6), np.fft.fftfreq(6))


def test_round_sends_a_half_to_the_even_neighbour() -> None:
    out = lowered("def k(x):\n    y = np.round(x)\n", {"x": 1})
    assert "__round_x0 = x" in out
    assert "__round_up1 = np.floor(__round_x0 + 0.5)" in out
    assert "np.mod(__round_up1, 2.0) != 0.0" in out, "the half-to-even correction is missing"
    x = np.array([0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 2.4, 2.6, 0.0])
    got = run_lowered("def k(x):\n    __probe__ = np.round(x)\n", {"x": 1}, x=x)
    assert np.array_equal(got, np.round(x)), f"{got} != {np.round(x)}"


def test_an_inlined_einsum_takes_the_result_dtype_of_all_its_operands() -> None:
    """vexx_k's ``np.einsum('abij,ab->aij', qr, vc_box)`` contracts a real table with a complex vector reached through a
    reshape."""
    from types import SimpleNamespace

    from hpcagent_bench.translators.numpyto_common.numpy_desugar import desugar_for_python_backend

    src = "def k(qr, vc, out):\n    vcb = vc.reshape((2, 3))\n    out[:] = np.einsum('abi,ab->ai', qr, vcb)\n"
    arrays = {"qr": (("A", "B", "I"), "float64"), "vc": (("S",), "complex128"), "out": (("A", "I"), "complex128")}
    kir = SimpleNamespace(
        kernel_name="k",
        input_args=list(arrays),
        arrays=[SimpleNamespace(name=name, shape=shape, dtype=dtype) for name, (shape, dtype) in arrays.items()],
        scalars=[],
    )
    assert "np.einsum('abi,ab->ai', qr, vcb)" in desugar_for_python_backend(src, kir, backend="dace")
    program = desugar_for_python_backend(src, kir, backend="numba")
    assert "np.einsum" not in program, program
    assert "vcb.dtype)" in program, program
    scope = {"np": np}
    run_source(program, scope)
    rng = np.random.default_rng(0)
    qr, vc = rng.random((2, 3, 4)), rng.random(6) + 1j * rng.random(6)
    out = np.zeros((2, 4), dtype=np.complex128)
    scope["k"](qr, vc, out)
    assert np.allclose(out, np.einsum("abi,ab->ai", qr, vc.reshape((2, 3))), rtol=1e-13, atol=0.0)
    # vexx_k's complex operand is an FFT of the grid: a transform is complex whatever it reads.
    fft_src = (
        "def k(qr, v, out):\n    vcb = np.fft.fft(v).reshape((2, 3))\n    out[:] = np.einsum('abi,ab->ai', qr, vcb)\n"
    )
    kir.arrays[1].dtype = "float64"
    fft_program = desugar_for_python_backend(fft_src, kir, backend="numba")
    assert "vcb.dtype)" in fft_program, fft_program
    # An operand of unknown kind may be the complex one, so a known real operand never decides.
    kir.arrays[1].dtype = None
    unknown = desugar_for_python_backend(src, kir, backend="numba")
    assert "qr.dtype)" in unknown, unknown


@pytest.mark.parametrize(
    ("src", "ranks_in", "scope", "expected", "unranked_src"),
    [
        # ls3df's fragment is complex and reaches ``np.linalg.norm`` through a conjugate; a table that cannot rank
        # ``z.conj()`` or ``a.flatten()`` leaves every handler declining on them.
        (
            "def k(a, z):\n    f = a.flatten()\n    c = z.conj()\n    d = z.conjugate()\n    e = np.conj(z)\n",
            {"a": 3, "z": 2},
            {"a": np.zeros((2, 3, 4)), "z": np.ones((2, 5), dtype=complex)},
            {"f": 1, "c": 2, "d": 2, "e": 2},
            None,
        ),
        # vexx_k gathers ``d = deexx[:, ii][ikb]`` through ``ikb = (...).reshape(-1)``.
        (
            "def k(a, deexx, ii):\n    f = a.reshape(-1)\n    g = np.reshape(a, -1)\n    d = deexx[:, ii][f]\n",
            {"a": 2, "deexx": 2},
            {"a": np.array([[0, 1], [2, 0]]), "deexx": np.ones((3, 2)), "ii": 1},
            {"f": 1, "g": 1, "d": 1},
            None,
        ),
        # vexx_k's ``np.sum(sf * np.einsum('gai,ai->ga', ...), axis=1)`` was lowered as a rank-3 reduction reading
        # ``.shape[2]`` off a matrix, because the einsum took its largest operand's rank.
        (
            "def k(t, b, u, w, f):\n"
            "    x = np.einsum('gai,ai->ga', t, b)\n"
            "    y = np.einsum('ij,jk', b, b)\n"
            "    z = np.einsum('i,j->ij', u, w)\n"
            "    s = np.einsum('ii', b)\n"
            "    p = f * x\n",
            {"t": 3, "b": 2, "u": 1, "w": 1, "f": 2},
            {"t": np.ones((2, 3, 3)), "b": np.ones((3, 3)), "u": np.ones(3), "w": np.ones(4), "f": np.ones((2, 3))},
            {"x": 2, "y": 2, "z": 2, "s": 0, "p": 2},
            # An ellipsis hides how many axes it covers, so it stays unranked rather than guessed.
            "def k(b):\n    e = np.einsum('...ij->...ji', b)\n",
        ),
    ],
    ids=["flatten-and-conjugate", "minus-one-reshape", "einsum-output-subscripts"],
)
def test_a_flatten_is_one_axis_and_a_conjugate_keeps_every_axis_of_its_receiver(
    src: str, ranks_in: dict[str, int], scope: dict[str, Any], expected: dict[str, int], unranked_src: str | None
) -> None:
    """The ranks ``rank_table`` assigns are numpy's own ``.ndim`` of each binding, evaluated on a scope."""
    fn = ast.parse(src).body[0]
    ranks = rank_table(fn, ranks_in)
    scope = {"np": np, **scope}
    want = {}
    for stmt in fn.body:
        scope[stmt.targets[0].id] = evaluate(ast.unparse(stmt.value), scope)
        want[stmt.targets[0].id] = np.ndim(scope[stmt.targets[0].id])
    assert want == expected
    assert {name: ranks.get(name) for name in want} == want
    if unranked_src is not None:
        assert "e" not in rank_table(ast.parse(unranked_src).body[0], {"b": 2})


def test_a_scatter_index_gathered_through_two_index_arrays_loops_over_one_broadcast_block() -> None:
    """``J[ia, ib, :]`` pairs ``ia`` with ``ib`` elementwise into ONE axis, plus the sliced one, so ``idx`` is rank 2."""
    src = "def k(J, ia, ib, w, out):\n    idx = J[ia, ib, :]\n    np.add.at(out, idx, w)\n    __probe__ = out\n"
    ranks = rank_table(ast.parse(src).body[0], {"J": 3, "ia": 1, "ib": 1, "w": 2, "out": 1})
    program = lowered(src, ranks)
    assert "out[idx[__scatter0_0, __scatter0_1]] += w[__scatter0_0, __scatter0_1]" in program, program
    assert "idx.shape[2]" not in program, program
    J, ia, ib = np.arange(18).reshape(3, 3, 2) % 4, np.array([0, 2]), np.array([1, 1])
    w = np.array([[1.0, 2.0], [4.0, 8.0]])
    got = run_lowered(src, ranks, J=J, ia=ia, ib=ib, w=w, out=np.zeros(4))
    want = np.zeros(4)
    np.add.at(want, J[ia, ib, :], w)
    assert np.array_equal(got, want), f"{got} != {want}"
    assert got[2] == 5.0, f"{got} != {want}"


def test_a_scatter_through_an_index_expression_accumulates_every_repeat() -> None:
    """vexx_k scatters through ``tabxx_box.reshape(...)`` and ``ikb.ravel()``."""
    src = "def k(a, idx, v):\n    np.add.at(a[:, 1], idx.reshape((4,)), v.ravel() + 1.0)\n    __probe__ = a\n"
    ranks = {"a": 2, "idx": 2, "v": 2}
    program = lowered(src, ranks)
    assert "np.add.at" not in program, program
    idx, v = np.array([[0, 2], [0, 0]]), np.array([[1.0, 2.0], [4.0, 8.0]])
    got = run_lowered(src, ranks, a=np.zeros((3, 2)), idx=idx, v=v)
    want = np.zeros((3, 2))
    np.add.at(want[:, 1], idx.reshape((4,)), v.ravel() + 1.0)
    assert np.array_equal(got, want), f"{got} != {want}"
    assert got[0, 1] == 16.0, f"{got} != {want}"


def test_a_negative_slice_bound_counts_from_the_end_of_its_axis() -> None:
    """A kept helper's slice argument is copied through a temp of this size: a bound taken as an offset from the start
    sizes it negative."""
    subscript = "Q[1:-2, -3:, :-1, -3:-1]"
    extents = sliced_extents(ast.parse(subscript, mode="eval").body, {"Q": ["N", "M", "L", "K"]}, set())
    sizes = {"N": 7, "M": 6, "L": 5, "K": 4}
    Q = np.zeros(tuple(sizes.values()))
    assert tuple(eval(token, sizes) for token in extents) == eval(subscript, {"Q": Q}).shape
    assert sliced_extents(ast.parse("Q[1:-k]", mode="eval").body, {"Q": ["N"]}, {"k"}) is None


def test_outer_ravels_an_operand_of_any_rank() -> None:
    a, b = np.arange(4.0).reshape(2, 2), np.arange(1.0, 5.0).reshape(2, 2)
    node = DesugarUnreplacedCalls({"a": 2, "b": 2}).visit(ast.parse("np.outer(a, b)", mode="eval").body)
    assert np.array_equal(eval(ast.unparse(node)), np.outer(a, b))
    node = DesugarUnreplacedCalls({"a": 1, "b": 1}).visit(ast.parse("np.outer(a, b)", mode="eval").body)
    assert "ravel" not in ast.unparse(node)


def respelled(src: str) -> str:
    return ast.unparse(DivisibleStridedSpan().visit(ast.parse(src)))


def spliced(src: str, symbols: tuple[str, ...] = ("st", "lo", "hi"), known: tuple[str, ...] = ()) -> str:
    return ast.unparse(inline_slice_only_extents(ast.parse(src), set(symbols), set(known)))


def test_a_bound_only_a_slice_reads_is_spliced_into_the_slice() -> None:
    """dace mints ONE opaque symbol per data-dependent slice-bound NAME."""
    got = spliced("d = hi - lo\nout[o:o + d * st:st] += x[lo:hi]")
    assert "d = hi - lo" not in got, "the definition must go, or dace still mints a symbol for it"
    assert got.splitlines()[-1] == "out[o:o + (hi - lo) * st:st] += x[lo:hi]"


def test_a_reassigned_bound_is_left_standing() -> None:
    """The first RHS is not the value at the second use, so splicing it would silently pick the wrong elements rather
    than refuse."""
    src = "d = hi - lo\nout[o:o + d * st:st] += x[lo:hi]\nd = hi + lo\nout[o:o + d * st:st] += x[lo:hi]"
    assert "d = hi - lo" in spliced(src)


def test_the_spliced_program_computes_what_the_named_one_did() -> None:
    """Executed rather than argued: the splice is an identity only if the definition is still the value at every read."""
    src = "def f(out, x, lo, hi, o, st):\n    d = hi - lo\n    out[o:o + d * st:st] += x[lo:hi]\n    return out\n"
    tree = ast.parse(src)
    after = ast.unparse(inline_slice_only_extents(ast.parse(src), {"st", "lo", "hi"}, set()))
    assert "d = hi - lo" not in after, "the pass did not fire, so this proves nothing"
    before_ns: dict = {}
    after_ns: dict = {}
    run_source(tree, before_ns, "<before>")
    run_source(ast.parse(after), after_ns, "<after>")
    for st in range(1, 5):
        for lo in range(5):
            for hi in range(lo, lo + 6):
                x = np.arange(hi + 1, dtype=np.float64)
                want = before_ns["f"](np.zeros(64), x, lo, hi, 3, st)
                got = after_ns["f"](np.zeros(64), x, lo, hi, 3, st)
                assert np.array_equal(want, got), f"st={st} lo={lo} hi={hi}"


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        # The ``broadcast`` refusal class, 108 of 141 REFUSED entries.
        (
            "acc += p[:, :, ky:ky + ((h + 2 * pad - k) // st * st + 1):st]",
            "acc += p[:, :, ky:ky + ((h + 2 * pad - k) // st + 1) * st:st]",
        ),
        # The idiom also appears with no lower bound at all, where ``upper`` IS the span.
        ("acc += p[:(a * st + 1):st]", "acc += p[:(a + 1) * st:st]"),
        # The rewrite is only sound because the span is a multiple of the STEP.
        ("acc += p[ky:ky + (a * 2 + 1):st]", "acc += p[ky:ky + (a * 2 + 1):st]"),
        # The respelling is an identity only for a POSITIVE step.
        ("acc += p[ky:ky + (a * -2 + 1):-2]", "acc += p[ky:ky + (a * -2 + 1):-2]"),
        ("acc += p[ky:ky + (a * st + 1):-st]", "acc += p[ky:ky + (a * st + 1):-st]"),
    ],
    ids=["tap-loop-span", "zero-based", "multiplier-is-not-the-step", "literal-reverse", "symbolic-reverse"],
)
def test_a_tap_loop_span_is_respelled_to_a_step_divisible_one(src: str, expected: str) -> None:
    assert respelled(src) == expected


def uniquified(src: str) -> str:
    fn = ast.parse(textwrap.dedent(src)).body[0]
    uniquify_nested_loop_targets(fn)
    return ast.unparse(fn)


@pytest.mark.parametrize(
    ("src", "present", "counts"),
    [
        # dace declares ONE variable per loop NAME, so nested loops sharing a name share a counter: the inner ``_ = 0``
        # resets the outer's, and if the inner ever breaks early the outer never ends.
        (
            """
            def k(a):
                for _ in range(200):
                    for _ in range(60):
                        a[0] += 1.0
            """,
            ["for _ in range(200)", "for it_nested1 in range(60)"],
            {"for _ in": 1},
        ),
        # Two loops in SEQUENCE reuse one dace variable safely -- the second starts after the first is done -- so
        # renaming them would churn every kernel that spells both counters ``i``.
        (
            """
            def k(a):
                for i in range(4):
                    a[i] = 1.0
                for i in range(3):
                    a[i] = 2.0
            """,
            [],
            {"for i in range": 2},
        ),
    ],
    ids=["nested", "sequential"],
)
def test_a_nested_loop_target_that_shadows_its_enclosing_one_is_renamed(
    src: str, present: list[str], counts: dict[str, int]
) -> None:
    got = uniquified(src)
    for text in present:
        assert text in got
    for text, count in counts.items():
        assert got.count(text) == count, got


def test_an_accumulator_reshaped_after_its_loop_gets_a_name_of_its_own() -> None:
    """``acc += tap`` UPDATES the binding in scope; it does not make a new one."""
    rewritten = value_versioned(
        "def k(a, out):\n"
        "    acc = np.zeros((1, 2, 4))\n"
        "    for i in range(3):\n"
        "        acc += a[2 * i:2 * i + 2, :][None, :, :]\n"
        "    acc = acc.reshape((2, 4))\n"
        "    acc += a[0, 0]\n"
        "    out[:] = acc\n"
    )
    # the accumulate BEFORE the rebind keeps the first name; the one after it moves with the rebind
    assert "acc += a[2 * i:2 * i + 2, :][None, :, :]" in rewritten
    assert "acc__v2 = acc.reshape((2, 4))" in rewritten
    assert "acc__v2 += a[0, 0]" in rewritten
    assert "out[:] = acc__v2" in rewritten


def test_an_accumulate_no_binding_owns_declines_the_whole_name() -> None:
    """An ``+=`` is a touch, so it has to be OWNED like a read before the name may split."""
    rewritten = value_versioned(
        "def k(a, out):\n"
        "    if a[0, 0] < 1:\n"
        "        acc = a[0:2, :] * 1.0\n"
        "        out[:] = acc\n"
        "        acc = a[2:4, :] * 1.0\n"
        "        out[:] = acc\n"
        "    acc += a[4:6, :]\n"
        "    out[0, 0] = 1.0\n"
    )
    assert "__v2" not in rewritten


def test_a_manifest_name_only_a_declared_shape_spells_is_frozen_to_its_value() -> None:
    assert kir_for("dwsconv2d").shape_only_consts == {"dilation": 1}
    unused, text = emit_("dwsconv2d")
    assert "dilation" not in set(re.findall(r"[A-Za-z_]\w*", text)), (
        "a name only a declared shape spells must reach the module as its literal, not a dc.symbol"
    )
    # premise: the stage spellings the body DOES convolve with are still there, as runtime scalars
    assert "depthwise_dilation: dc.int64" in text
    assert "pointwise_dilation: dc.int64" in text
    # The freeze is sound only because nothing else can observe the name.
    assert not kir_for("dwsconv2d").shape_only_consts.keys() & {"kernel_size", "height", "width"}
    assert "kernel_size = dc.symbol('kernel_size'" in text


def test_the_frozen_declared_extent_is_the_one_the_body_computes() -> None:
    """Text alone does not settle a broadcast: the two extents have to be the SAME sympy expression once python
    evaluates the annotation."""
    pytest.importorskip("dace")
    import dace as dc

    kir = freeze_shape_only_parameters(freeze_pinned_extent_scalars(kir_for("dwsconv2d")))
    annotation = array_annotation(next(a for a in kir.arrays if a.name == "out"))
    scope = {
        "dc": dc,
        "depthwise_padding": 0,
        "pointwise_padding": 0,
        "stride": 1,
        **{
            n: dc.symbol(n, dtype=dc.int64, positive=True)
            for n in ("batch_size", "out_channels", "height", "width", "kernel_size")
        },
    }
    extents = evaluate(f"({annotation[len('dc_float[') : -1]},)", scope)
    assert extents[2] == scope["height"] - scope["kernel_size"] + 1
    assert extents[3] == scope["width"] - scope["kernel_size"] + 1


def test_a_shape_only_extent_is_frozen_in_the_kernel_body_as_well_as_its_declarations() -> None:
    """mlp declares every layer width through S0/S1/S2 and names none of them in its body."""
    widths = {name: BenchSpec.load("mlp").parameters["S"][name] for name in ("S0", "S1", "S2")}
    assert kir_for("mlp").shape_only_consts == widths
    unused, text = emit_("mlp")
    kernel = text[text.index("def mlp(") :]
    assert not set(re.findall(r"[A-Za-z_]\w*", kernel)) & {"S0", "S1", "S2"}, kernel[:400]


AUG_SYMBOLS = {"n": 4, "m": 5}
AUG_SHAPES = {"v": "(n,)", "idx": "(n,)", "sq": "(3, 3)", "f": "(m, 3)", "g": "(m,)", "out": "(3, 3)"}
AUG_BENCH = {
    "benchmark": {
        "name": "aug",
        "short_name": "aug",
        "relative_path": "",
        "module_name": "aug",
        "func_name": "aug",
        "parameters": {"S": AUG_SYMBOLS},
        "input_args": ["v", "idx", "sq", "f", "g", "out"],
        "array_args": ["v", "idx", "sq", "f", "g", "out"],
        "output_args": ["f", "g", "out"],
        "init": {"arrays": AUG_SHAPES, "dtypes": {"idx": "int64"}},
    }
}
#: One augmented store per row, as the body of ``aug(v, idx, sq, f, g, out)``.
AUG_FORMS = {
    "element_through_a_scalar_index": "for j in range(idx.shape[0]):\n    aj = idx[j]\n    f[aj, 0] -= v[j]\n",
    "slice": "f[1:4, 1] -= v[0:3]\n",
    "scalar_name": "acc = 0.0\nfor j in range(v.shape[0]):\n    acc -= v[j]\nout[0, 0] = acc\n",
    "local_array_name": "tmp = np.copy(sq)\ntmp *= 2.0\nout[:] = tmp\n",
    "local_array_matmul": "tmp = np.copy(sq)\ntmp @= sq\nout[:] = tmp\n",
    "array_name_rebound_to_another_rank": "tmp = np.copy(sq)\ntmp += sq\ntmp = tmp.reshape((9,))\nout[0, :] = tmp[0:3]\n",
    "counter_bound_by_a_cast": "k = int(idx[1])\nk += 1\nout[0, 0] = v[k]\n",
    "fancy_index_with_repeats": "g[idx] -= v\n",
    "np_add_at_loop": "np.add.at(g, idx, v)\n",
    # cp2k_density_matrix_trs4's shape: one index array used twice.
    "several_index_arrays": "tmp = np.copy(sq)\nrows = idx[1:3] % 3\ntmp[rows, rows] -= v[1:3]\nout[:] = tmp\n",
}


def augmented_kernel(body: str) -> str:
    return "import numpy as np\n\n\ndef aug(v, idx, sq, f, g, out):\n" + textwrap.indent(body, "    ")


def augmented_program(tmp: pathlib.Path, body: str) -> str:
    (tmp / "aug_numpy.py").write_text(augmented_kernel(body))
    (tmp / "aug.json").write_text(json.dumps(AUG_BENCH))
    return emit_dace(parse_kernel(tmp / "aug_numpy.py", tmp / "aug.json"))


def augmented_arrays() -> dict[str, np.ndarray]:
    """``idx`` repeats 0 where ``v`` repeats 1.5: an update applied once and one applied per repeat differ."""
    return {
        "v": np.array([1.5, 2.0, 1.5, 4.0]),
        "idx": np.array([0, 2, 0, 3], dtype=np.int64),
        "sq": np.arange(9.0).reshape(3, 3) * 0.5 + 1.0,
        "f": np.arange(15.0).reshape(5, 3) + 1.0,
        "g": np.arange(5.0) + 1.0,
        "out": np.zeros((3, 3)),
    }


def parsed_augmented_program(tmp: pathlib.Path, program: str) -> "SDFG":
    """The SDFG dace's frontend builds from an emitted ``program``, read off disk as dace requires, at fp64."""
    generate_framework("dace_cpu_parallel").set_datatype("float64")
    path = tmp / "aug_dace.py"
    path.write_text(program)
    spec = importlib.util.spec_from_file_location(f"aug_dace_{tmp.name}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        return module.aug.to_sdfg(simplify=False)
    finally:
        sys.modules.pop(spec.name, None)


@pytest.mark.parametrize("form", AUG_FORMS)
def test_an_augmented_store_parses_to_an_sdfg_without_a_wcr_edge(form: str, tmp_path: pathlib.Path) -> None:
    """A WCR edge is what canonicalization turns into the ``dace::CopyND`` CPF refuses (gromacs_nbnxm)."""
    program = augmented_program(tmp_path, AUG_FORMS[form])
    stores = [ast.unparse(n) for n in ast.walk(ast.parse(program)) if isinstance(n, ast.AugAssign)]
    assert not stores, program
    sdfg = parsed_augmented_program(tmp_path, program)
    wcr = [
        f"{edge.src} -> {edge.dst}: {edge.data.wcr}"
        for sub in sdfg.all_sdfgs_recursive()
        for state in sub.states()
        for edge in state.edges()
        if edge.data.wcr is not None
    ]
    assert not wcr, wcr


@pytest.mark.integration
@pytest.mark.parametrize("form", AUG_FORMS)
def test_an_augmented_store_computes_what_numpy_computes(form: str, tmp_path: pathlib.Path) -> None:
    """numpy buffers ``g[idx] -= v``, so a repeated index is updated once; a WCR subtracts every repeat."""
    body = AUG_FORMS[form]
    want = augmented_arrays()
    scope: dict[str, Any] = {}
    run_source(augmented_kernel(body), scope, "aug_numpy")
    scope["aug"](**want)
    sdfg = parsed_augmented_program(tmp_path, augmented_program(tmp_path, body))
    sdfg.build_folder = str(tmp_path / "build")
    got = augmented_arrays()
    sdfg.compile()(**got, **AUG_SYMBOLS)
    for name in ("f", "g", "out"):
        np.testing.assert_allclose(got[name], want[name], rtol=1e-14, atol=0.0, err_msg=name)


def test_an_augmented_store_evaluates_a_call_in_its_index_once(tmp_path: pathlib.Path) -> None:
    """The target is spelled twice in a read-modify-write, and a call spelled twice runs twice."""
    program = augmented_program(tmp_path, "g[np.argmax(v)] += 1.0\n")
    assert not [n for n in ast.walk(ast.parse(program)) if isinstance(n, ast.AugAssign)], program
    assert program.count("np.argmax(v)") == 1, program


COMPLEX_ACCESSOR = re.compile(r"np\.(?:real|imag|conj)\(|\.(?:real|imag)\b")


def eigh_accessor_lines(text: str) -> list[str]:
    """Lines of the lowered eigh Jacobi that read a complex accessor."""
    return [line.strip() for line in text.splitlines() if "__eigh" in line and COMPLEX_ACCESSOR.search(line)]


def test_ls3df_eighs_on_real_blocks_lower_to_the_real_jacobi() -> None:
    """ls3df's operands are real only through helper parameters, helper returns and a preset scalar (``half_inv_h2``)."""
    unused, text = emit_("ls3df_scf")
    assert "__eigh" in text
    assert eigh_accessor_lines(text) == []


@pytest.mark.parametrize(
    ("src", "flipped"),
    [
        ("x[::-1]", "np.flip(x, axis=0)"),
        ("x[:, ::-1]", "np.flip(x, axis=1)"),
        ("x[1:3, :, ::-1]", "np.flip(x[1:3], axis=2)"),
        ("x[2, ::-1]", "np.flip(x[2], axis=0)"),
        ("x[:, 3:0:-1]", "np.flip(x[:, 1:4], axis=1)"),
        ("x[:, 2::-1, ::-1]", "np.flip(x[:, :3], axis=(1, 2))"),
        ("x[:, :1:-1]", "np.flip(x[:, 2:], axis=1)"),
    ],
)
def test_a_reversed_read_is_a_flip_of_the_positive_step_slice(src: str, flipped: str) -> None:
    """dace refuses a negative step."""
    out = ast.unparse(DesugarReverseSlice().visit(ast.parse(src, mode="eval")))
    assert out == flipped
    x = np.arange(60.0).reshape(3, 4, 5)
    assert np.array_equal(eval(src, {"x": x}), eval(out, {"x": x, "np": np}))  # noqa: S307 - literal test strings


@pytest.mark.parametrize("src", ["x[i, ::-1]", "x[:, -1::-1]", "x[::-2]", "x[None, ::-1]"])
def test_a_reversed_read_the_ascending_slice_cannot_spell_is_kept(src: str) -> None:
    assert ast.unparse(DesugarReverseSlice().visit(ast.parse(src, mode="eval"))) == src


@pytest.mark.parametrize(
    ("src", "folded"),
    [("np.sqrt(2.0)", "1.4142135623730951"), ("np.exp(-1.0)", "0.36787944117144233"), ("np.log(0.0)", "np.log(0.0)")],
)
def test_numpy_math_on_a_literal_folds_to_a_weak_python_float(src: str, folded: str) -> None:
    assert ast.unparse(FoldLiteralMath().visit(ast.parse(src, mode="eval"))) == folded


def test_manifest_constraints_over_sizes_are_asserted_with_pinned_knobs_folded() -> None:
    rendered = RenderedProgram(
        name="kernel",
        params=[],
        body=[],
        symbol_names=["height", "out_ch"],
        symbol_defs=[],
        renames={"out_channels": "out_ch"},
        pinned={"groups": 4},
        needs_complex=False,
    )
    constraints = ["height % 16 == 0", "out_channels % groups == 0", "alpha > 0", "groups > 1"]
    assert size_assertions(constraints, rendered) == ["assert height % 16 == 0", "assert out_ch % 4 == 0"]


# Reproducer: mnist_infer at float64 read its float32 weights as float64 and returned values around 1e37.
def test_an_array_the_manifest_pins_to_float32_does_not_follow_the_run_precision() -> None:
    unused, pinned = emit_("mnist_infer")
    assert "w1: dc.float32[H, D]" in pinned
    assert "logits: dc.float32[N, K]" in pinned
    unused, unpinned = emit_("mlp")
    assert "dc.float32" not in unpinned
    assert "dc_float[" in unpinned


# Reproducer: matmul_min_subtract's shape () input was a by-value scalar, and the C ABI passes every array by pointer.
def test_a_zero_dimensional_argument_is_an_array_of_one_element() -> None:
    unused, source = emit_("matmul_min_subtract")
    assert "constant_value: dc_float[1]" in source
    assert "np.minimum(x1, constant_value[0])" in source
    assert "x2 - constant_value[0]" in source


@pytest.mark.parametrize("read", ["c", "c[()]", "c[...]"])
def test_every_spelling_of_a_zero_dimensional_array_reads_and_writes_its_element(read: str) -> None:
    rewrite = ElementOfZeroDim({"c"})
    assert ast.unparse(rewrite.visit(ast.parse(f"x[i] = {read} * y"))) == "x[i] = c[0] * y"
    assert ast.unparse(rewrite.visit(ast.parse(f"{read} += x[i]"))) == "c[0] += x[i]"


@pytest.mark.parametrize("element", ["c[()]", "c[...]"])
def test_an_assigned_element_of_a_zero_dimensional_array_is_written(element: str) -> None:
    assert ast.unparse(ElementOfZeroDim({"c"}).visit(ast.parse(f"{element} = x[i]"))) == "c[0] = x[i]"


# Reproducer: `c = c * 2` binds a local in numpy, and the rewrite wrote it into the caller's array.
@pytest.mark.parametrize("statement", ["c = c * 2", "d, c = x, y"])
def test_a_zero_dimensional_argument_that_is_bound_again_is_refused(statement: str) -> None:
    with pytest.raises(ValueError, match="0-d array c"):
        ElementOfZeroDim({"c"}).visit(ast.parse(statement))
