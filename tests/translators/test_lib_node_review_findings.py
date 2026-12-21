# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering rules of ``lib_nodes`` and the numpy desugar: each computes what numpy computes or refuses the form."""

import ast
import pathlib

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_c.emit import emit_c
from hpcagent_bench.translators.numpyto_common.frontend import HELPERS_KEPT_DISABLED, emit_with_inline_fallback
from hpcagent_bench.translators.numpyto_common.numpy_desugar.einsum import tensordot_axes
from tests.translators.test_translator_review_findings import kernel_ir, run_c


# Reproducer: det / inv of an integer matrix ran the elimination (and its ``/``) in integer arithmetic
@pytest.mark.parametrize("fn", ["det", "inv"])
def test_linalg_of_an_integer_matrix_is_float(fn: str, tmp_path: pathlib.Path) -> None:
    body = (
        "import numpy as np\ndef k(out):\n    m = np.zeros((2, 2), dtype=np.int64)\n"
        "    m[0, 0] = 2\n    m[0, 1] = 1\n    m[1, 0] = 1\n    m[1, 1] = 2\n"
        f"    r = np.linalg.{fn}(m)\n    out[:] = r\n"
    )
    shape = "(1,)" if fn == "det" else "(2, 2)"
    kir = kernel_ir(tmp_path, body, {"out": shape}, ["out"])
    out = np.zeros(1 if fn == "det" else (2, 2))
    run_c(emit_c(kir, fn_name="k"), tmp_path, [out])
    m = np.array([[2, 1], [1, 2]])
    np.testing.assert_allclose(out, np.atleast_1d(getattr(np.linalg, fn)(m)) if fn == "det" else np.linalg.inv(m))


# Reproducer: np.median of an array with a NaN is NaN, the sorted middle is not
@pytest.mark.parametrize("library", [False, True])
def test_median_with_nan_is_nan(library: bool, tmp_path: pathlib.Path) -> None:
    body = "import numpy as np\ndef k(a, out):\n    out[0] = np.median(a)\n"
    kir = kernel_ir(tmp_path, body, {"a": "(N,)", "out": "(1,)"}, ["out"], sort_library=library)
    a = np.array([3.0, np.nan, 1.0, 2.0, 9.0, 4.0, 5.0, 7.0])
    out = np.zeros(1)
    src = emit_c(kir, fn_name="k")
    assert ("npb_sort_double" in src) == library
    run_c(src, tmp_path, [a, out])
    np.testing.assert_array_equal(out, [np.median(a)])


# Reproducer: tensordot axes=3 on rank-2 operands gave range(-1, 2), the lib_nodes twin refuses it
def test_tensordot_axes_past_the_rank_is_declined() -> None:
    call = ast.parse("np.tensordot(a, b, 3)", mode="eval").body
    assert isinstance(call, ast.Call)
    assert tensordot_axes(call, 2, 2) is None


# Reproducer: einsum took each index extent from the first operand carrying it, so an extent-1 operand placed first
# bounded the loop at 1 and one placed later was read past its end
@pytest.mark.parametrize("subs", ["j,ij->i", "ij,j->i"])
def test_einsum_refuses_a_broadcast_operand(subs: str, tmp_path: pathlib.Path) -> None:
    ops = "v, a" if subs.startswith("j,") else "a, v"
    body = f"import numpy as np\ndef k(a, v, out):\n    out[:] = np.einsum('{subs}', {ops})\n"
    with pytest.raises(NotImplementedError, match="not supported"):
        emit_c(kernel_ir(tmp_path, body, {"a": "(3, 4)", "v": "(1,)", "out": "(3,)"}, ["out"]), fn_name="k")


# Reproducer: ``emit_with_inline_fallback`` retried on any ``Exception``, so a bug in the kept-helper attempt (a
# KeyError) was hidden whenever the inlined retry happened to succeed
def test_inline_fallback_retries_only_a_refusal() -> None:
    calls: list[bool] = []

    def refuses_kept_helpers() -> str:
        calls.append(HELPERS_KEPT_DISABLED.get())
        if not calls[-1]:
            raise NotImplementedError("kept helper")
        return "inlined"

    assert emit_with_inline_fallback(refuses_kept_helpers) == "inlined"
    assert calls == [False, True]

    def has_a_bug() -> str:
        if HELPERS_KEPT_DISABLED.get():
            return "inlined"
        raise KeyError("bug")

    with pytest.raises(KeyError):
        emit_with_inline_fallback(has_a_bug)


# Reproducer: two ``binding_counts`` (one missed ``for`` / ``with`` / walrus targets, the other counted an update once)
def test_binding_counts_is_one_rule() -> None:
    from hpcagent_bench.translators.numpyto_common.frontend import shape_arith, shapes

    fn = ast.parse("def f(a):\n    n = 1\n    for i in a:\n        n += i\n    m = (j := 2)\n").body[0]
    assert isinstance(fn, ast.FunctionDef)
    assert shape_arith.binding_counts(fn) == {"n": 3, "i": 1, "m": 1, "j": 1}
    assert shapes.binding_counts is shape_arith.binding_counts


# Reproducer: ``provably_integer`` in ``extents`` knew only literals and tagged names, so ``np.floor_divide(i + 1, k)``
# over integer locals took the float floor path while the signature pass knew ``i + 1`` is an integer
def test_integer_operands_include_integer_arithmetic() -> None:
    from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import all_integer_operands

    args = [ast.parse(text, mode="eval").body for text in ("i + 1", "-k", "len(x)", "i // k if k else 0")]
    assert all_integer_operands(args, {"i": "int64", "k": "int32", "x": "float64"})
    assert not all_integer_operands([ast.parse("i / k", mode="eval").body], {"i": "int64", "k": "int64"})
    assert not all_integer_operands([ast.parse("i + 1.5", mode="eval").body], {"i": "int64"})
