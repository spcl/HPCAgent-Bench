# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``None`` used as a sentinel value -- the single largest C/Fortran-emit refusal cause."""

import ast

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_c.emit import emit_c
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from hpcagent_bench.translators.numpyto_common.lowering import lower
from hpcagent_bench.translators.numpyto_common.tuple_desugar import drop_dead_none_bindings
from tests.translators import op_oracle
from tests.translators.op_oracle import run_op

NATIVE = ("c", "cpp", "fortran")


def kir_for(
    src: str, func: str, inputs: list[str], outputs: list[str], shapes: dict[str, str], syms: dict[str, int]
) -> KernelIR:
    """``parse_kernel`` against a throwaway source + bench_info -- the real file-reading entry point, matching the
    sibling ``test_generator_tuple_fold.py``."""
    return op_oracle.parse_source(src, func, inputs, outputs, shapes, syms)


# (a) a helper that returns None OR a tuple

TAP_RANGE_SRC = (
    "import numpy as np\n"
    "def _tap_range(in_size, out_size, stride, padding, dilation, k):\n"
    " numer = padding - k * dilation\n"
    " lo = max(0, -(-numer // stride))\n"
    " hi = min(in_size, (out_size - 1 + padding - k * dilation) // stride + 1)\n"
    " if lo >= hi:\n"
    "  return None\n"
    " ol_lo = lo * stride - padding + k * dilation\n"
    " ol_hi = (hi - 1) * stride - padding + k * dilation + 1\n"
    " return lo, hi, ol_lo, ol_hi\n"
    "def f(x, weight, stride, padding, dilation, out):\n"
    " kd = weight.shape[0]\n"
    " n = x.shape[0]\n"
    " for k in range(kd):\n"
    "  tap = _tap_range(n, out.shape[0], stride, padding, dilation, k)\n"
    "  if tap is None:\n"
    "   continue\n"
    "  lo, hi, ol_lo, ol_hi = tap\n"
    "  for idx in range(lo, hi):\n"
    "   out[ol_lo + (idx - lo) * stride] += x[idx] * weight[k]\n"
)

TAP_RANGE_SHAPES = {"x": "(N,)", "weight": "(K,)", "out": "(M,)"}
TAP_RANGE_SYMS = {"N": 2, "K": 3, "M": 2}


def test_none_or_tuple_helper_numeric_and_skips_the_empty_tap() -> None:
    # stride=1, padding=2, dilation=2 over a 2-wide input / 3-tap kernel makes k=0 and k=2 land entirely outside the
    # input (an empty range -> None -> skip) and only k=1 contribute -- this exercises BOTH the skip and the live path,
    # not just one.
    x = np.array([1.0, 2.0])
    weight = np.array([10.0, 20.0, 30.0])
    res = run_op(
        TAP_RANGE_SRC,
        "f",
        {"x": x, "weight": weight, "stride": 1, "padding": 2, "dilation": 2},
        {"out": (2,)},
        TAP_RANGE_SYMS,
        shapes=TAP_RANGE_SHAPES,
        backends=NATIVE,
    )
    assert res == {"c": "ok", "cpp": "ok", "fortran": "ok"}, res


TAP_HELPER = (
    "import numpy as np\n"
    "def _tap_range(in_size, out_size, stride, padding, dilation, k):\n"
    " numer = padding - k * dilation\n"
    " lo = max(0, -(-numer // stride))\n"
    " hi = min(in_size, (out_size - 1 + padding - k * dilation) // stride + 1)\n"
    " if lo >= hi:\n"
    "  return None\n"
    " ol_lo = lo * stride - padding + k * dilation\n"
    " ol_hi = (hi - 1) * stride - padding + k * dilation + 1\n"
    " return lo, hi, ol_lo, ol_hi\n"
)

#: The shape ``_conv_transpose3d`` actually has: one call per axis, each guarded where it is bound, and every unpack
#: deferred to the innermost body -- only there is every tap known to be in range.
TAP_NESTED_SRC = (
    TAP_HELPER + "def f(x, weight, stride, padding, dilation, out):\n"
    " kd = weight.shape[0]\n"
    " n = x.shape[0]\n"
    " for ky in range(kd):\n"
    "  ry = _tap_range(n, out.shape[0], stride, padding, dilation, ky)\n"
    "  if ry is None:\n"
    "   continue\n"
    "  for kx in range(kd):\n"
    "   rx = _tap_range(n, out.shape[0], stride, padding, dilation, kx)\n"
    "   if rx is None:\n"
    "    continue\n"
    "   lo, hi, ol_lo, ol_hi = ry\n"
    "   lo2, hi2, ol_lo2, ol_hi2 = rx\n"
    "   for idx in range(lo, hi):\n"
    "    for jdx in range(lo2, hi2):\n"
    "     out[ol_lo + (idx - lo) * stride] += x[idx] * x[jdx] * weight[ky] * weight[kx]\n"
)


def test_none_or_tuple_helper_nested_numeric_and_skips_both_empty_taps() -> None:
    res = run_op(
        TAP_NESTED_SRC,
        "f",
        {"x": np.array([1.0, 2.0]), "weight": np.array([10.0, 20.0, 30.0]), "stride": 1, "padding": 2, "dilation": 2},
        {"out": (2,)},
        TAP_RANGE_SYMS,
        shapes=TAP_RANGE_SHAPES,
        backends=NATIVE,
    )
    assert res == {"c": "ok", "cpp": "ok", "fortran": "ok"}, res


def test_none_or_tuple_helper_two_unpacks_of_one_sentinel_still_refuses() -> None:
    """NEGATIVE: the deferred form binds the helper's locals ONCE at the call site, so it holds only while the sentinel
    has exactly one consumer."""
    src = (
        TAP_HELPER + "def f(x, weight, stride, padding, dilation, out):\n"
        " kd = weight.shape[0]\n"
        " n = x.shape[0]\n"
        " for k in range(kd):\n"
        "  tap = _tap_range(n, out.shape[0], stride, padding, dilation, k)\n"
        "  if tap is None:\n"
        "   continue\n"
        "  for j in range(2):\n"
        "   lo, hi, ol_lo, ol_hi = tap\n"
        "   lo2, hi2, ol_lo2, ol_hi2 = tap\n"
        "   for idx in range(lo, hi):\n"
        "    out[ol_lo + (idx - lo) * stride] += x[idx] * weight[k]\n"
    )
    with pytest.raises(NotImplementedError, match=r"_tap_range.*out-parameters have no one layout"):
        kir_for(
            src,
            "f",
            ["x", "weight", "stride", "padding", "dilation", "out"],
            ["out"],
            TAP_RANGE_SHAPES,
            TAP_RANGE_SYMS,
        )


def test_none_or_tuple_helper_wrong_guard_shape_still_refuses() -> None:
    # NEGATIVE: the caller wraps the live path in ``if tap is not None:`` with no ``continue`` -- not the recognised
    # "guard responds with a plain control statement" shape, so the helper is NOT spliced and keeps its un-emittable
    # early ``return None``.
    src = (
        "import numpy as np\n"
        "def _tap_range(in_size, out_size, stride, padding, dilation, k):\n"
        " numer = padding - k * dilation\n"
        " lo = max(0, -(-numer // stride))\n"
        " hi = min(in_size, (out_size - 1 + padding - k * dilation) // stride + 1)\n"
        " if lo >= hi:\n"
        "  return None\n"
        " ol_lo = lo * stride - padding + k * dilation\n"
        " ol_hi = (hi - 1) * stride - padding + k * dilation + 1\n"
        " return lo, hi, ol_lo, ol_hi\n"
        "def f(x, weight, stride, padding, dilation, out):\n"
        " kd = weight.shape[0]\n"
        " n = x.shape[0]\n"
        " for k in range(kd):\n"
        "  tap = _tap_range(n, out.shape[0], stride, padding, dilation, k)\n"
        "  if tap is not None:\n"
        "   lo, hi, ol_lo, ol_hi = tap\n"
        "   for idx in range(lo, hi):\n"
        "    out[ol_lo + (idx - lo) * stride] += x[idx] * weight[k]\n"
    )
    # The splice declines, so the helper has to become a real function -- and it cannot: C has one return slot and
    # nothing classifies which member of ``lo, hi, ol_lo, ol_hi`` is an out-param.
    with pytest.raises(NotImplementedError, match=r"_tap_range.*out-parameters have no one layout"):
        kir_for(
            src,
            "f",
            ["x", "weight", "stride", "padding", "dilation", "out"],
            ["out"],
            TAP_RANGE_SHAPES,
            TAP_RANGE_SYMS,
        )


# (b) a first-iteration accumulator

ACC_TERNARY_SRC = (
    "import numpy as np\n"
    "def f(x, out):\n"
    " n = x.shape[0]\n"
    " acc = None\n"
    " for i in range(n):\n"
    "  tap = x[i, :]\n"
    "  acc = tap if acc is None else np.maximum(acc, tap)\n"
    " out[:] = acc\n"
)

ACC_IFELSE_SRC = (
    "import numpy as np\n"
    "def f(x, out):\n"
    " n = x.shape[0]\n"
    " acc = None\n"
    " for i in range(n):\n"
    "  tap = x[i, :]\n"
    "  if acc is None:\n"
    "   acc = tap.copy()\n"
    "  else:\n"
    "   acc = np.maximum(acc, tap)\n"
    " out[:] = acc\n"
)

ACC_SHAPES = {"x": "(N,M)", "out": "(M,)"}
ACC_SYMS = {"N": 4, "M": 3}


@pytest.mark.parametrize("src", [ACC_TERNARY_SRC, ACC_IFELSE_SRC], ids=["ternary", "if_else"])
def test_accumulator_peels_to_a_flag(src: str) -> None:
    # Structural: no None literal, an explicit __acc_seen-style flag toggling 0 -> 1 once.
    kir = kir_for(src, "f", ["x", "out"], ["out"], ACC_SHAPES, ACC_SYMS)
    body = ast.unparse(kir.tree)
    assert "None" not in body
    assert "_seen" in body
    assert body.count(" = 1") >= 1


@pytest.mark.parametrize("src", [ACC_TERNARY_SRC, ACC_IFELSE_SRC], ids=["ternary", "if_else"])
def test_accumulator_all_negative_input_distinguishes_identity_from_zero_seed(src: str) -> None:
    # The bug most likely to slip through a wrong fix: seeding the accumulator with 0.0 (instead of genuinely peeling
    # the first tap) gives the WRONG answer whenever every element is negative, since max(0.0, negative...) never drops
    # below 0.
    x = -np.abs(np.random.default_rng(0).standard_normal((4, 3)))
    res = run_op(src, "f", {"x": x}, {"out": (3,)}, ACC_SYMS, shapes=ACC_SHAPES, backends=NATIVE)
    assert res == {"c": "ok", "cpp": "ok", "fortran": "ok"}, res
    assert np.all(x < 0)  # the input premise the test relies on


def test_accumulator_straight_line_no_loop_still_refuses() -> None:
    # NEGATIVE: no loop at all -- a genuinely data-dependent None (the runtime ``flag`` decides whether ``acc`` is ever
    # bound), which is a real runtime question, not a first-iteration toggle.
    src = (
        "import numpy as np\n"
        "def f(x, flag, out):\n"
        " acc = None\n"
        " if flag > 0:\n"
        "  acc = x\n"
        " if acc is None:\n"
        "  out[:] = 0.0\n"
        " else:\n"
        "  out[:] = acc\n"
    )
    kir = kir_for(src, "f", ["x", "flag", "out"], ["out"], {"x": "(N,)", "out": "(N,)"}, {"N": 4})
    with pytest.raises(NotImplementedError, match="None"):
        emit_c(lower(kir), fn_name="f")


# (c) a default-argument sentinel

DEFAULT_STRIDE_SRC = (
    "import numpy as np\n"
    "def _default_stride(stride, k):\n"
    " if stride is None:\n"
    "  stride = k\n"
    " return stride\n"
    "def f(x, k, out):\n"
    " s = _default_stride(None, k)\n"
    " n = x.shape[0]\n"
    " total = 0.0\n"
    " for i in range(0, n, s):\n"
    "  total = total + x[i]\n"
    " out[0] = total\n"
)


def test_default_argument_sentinel_numeric() -> None:
    x = np.arange(8, dtype=np.float64)
    res = run_op(
        DEFAULT_STRIDE_SRC,
        "f",
        {"x": x, "k": 3},
        {"out": (1,)},
        {"N": 8},
        shapes={"x": "(N,)", "out": "(1,)"},
        backends=NATIVE,
    )
    assert res == {"c": "ok", "cpp": "ok", "fortran": "ok"}, res


def test_default_argument_sentinel_survives_broken_adjacency() -> None:
    # An unrelated statement (``unrelated = other + 1.0``) sits between the reassigned param's ``None`` init and the
    # guard that resolves it, so the STRICT adjacency rule does not fire and the init IS read again through the guard's
    # own rebind.
    src = (
        "import numpy as np\n"
        "def _default_stride(stride, k, other):\n"
        " unrelated = other + 1.0\n"
        " if stride is None:\n"
        "  stride = k\n"
        " return stride + unrelated\n"
        "def f(x, k, other, out):\n"
        " out[0] = _default_stride(None, k, other)\n"
    )
    kir = kir_for(src, "f", ["x", "k", "other", "out"], ["out"], {"x": "(N,)", "out": "(1,)"}, {"N": 4})
    assert "None" not in emit_c(lower(kir), fn_name="f")
    res = run_op(
        src,
        "f",
        {"x": np.zeros(4), "k": 3, "other": 2.5},
        {"out": (1,)},
        {"N": 4},
        shapes={"x": "(N,)", "out": "(1,)"},
        backends=NATIVE,
    )
    assert res == {"c": "ok", "cpp": "ok", "fortran": "ok"}, res


def test_a_sentinel_an_is_none_test_still_inspects_is_kept() -> None:
    # NEGATIVE: here the ``None`` IS the value being read, so the branch-rebind rule must stand back -- dropping the
    # write would change what the surviving test sees.
    fn = ast.parse(
        "def h(a, out):\n seen = None\n if a[0] > 0:\n  seen = a[0]\n if seen is not None:\n  out[0] = seen\n"
    ).body[0]
    drop_dead_none_bindings(fn)
    assert "seen = None" in ast.unparse(fn)
