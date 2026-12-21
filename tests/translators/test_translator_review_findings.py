# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Each lowering below either computes what numpy computes or refuses the form; none may silently mean something else.

Kernels are emitted through the real ``parse_kernel -> lower -> emit_c`` path. Where the claim is numeric the C is
compiled with gcc and compared against numpy.
"""

import ast
import ctypes
import json
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_c.emit import emit_c, emit_c_omp
from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import resolve_negative, slice_count
from hpcagent_bench.translators.numpyto_common.lib_nodes.pad import pad_mode_str
from hpcagent_bench.translators.numpyto_common.lowering import lower

N = 8


def kernel_ir(
    d: pathlib.Path,
    body: str,
    arrays: dict[str, str],
    outs: list[str],
    params: dict[str, int] | None = None,
    sort_library: bool = False,
) -> KernelIR:
    """Lower ``body`` (a ``k(...)`` over ``arrays``, in order) to a KernelIR."""
    (d / "k_numpy.py").write_text(body)
    names = list(arrays)
    (d / "k.json").write_text(
        json.dumps(
            {
                "benchmark": {
                    "name": "k",
                    "short_name": "k",
                    "relative_path": ".",
                    "module_name": "k",
                    "func_name": "k",
                    "domain": "d",
                    "dwarf": "d",
                    "parameters": {"S": params or {"N": N}},
                    "init": {"func_name": "", "input_args": [], "output_args": [], "arrays": arrays},
                    "input_args": names,
                    "array_args": names,
                    "output_args": outs,
                }
            }
        )
    )
    return lower(parse_kernel(d / "k_numpy.py", d / "k.json"), sort_library=sort_library)


def run_c(src: str, tmp_path: pathlib.Path, arrays: list[np.ndarray], n: int = N) -> None:
    """Compile ``src`` (symbol ``k``) and call it as ``k(*arrays, n)``; arrays are updated in place."""
    assert shutil.which("gcc") is not None, "gcc is not on PATH; the numeric checks need it"
    c, so = tmp_path / "k.c", tmp_path / "k.so"
    c.write_text(src)
    subprocess.run(["gcc", "-O1", "-shared", "-fPIC", "-o", str(so), str(c), "-lm"], check=True, capture_output=True)
    fn = ctypes.CDLL(str(so)).k
    fn.argtypes = [ctypes.c_void_p] * len(arrays) + [ctypes.c_int64]
    fn(*[a.ctypes.data_as(ctypes.c_void_p) for a in arrays], ctypes.c_int64(n))


VEC = {"a": "(N,)", "b": "(N,)", "out": "(N,)"}


# Reproducer: 1.0 // 0.1 is 9.0 in numpy but floor(1.0 / 0.1) = 10.0 in C
def test_float_floordiv_follows_numpys_divmod(tmp_path: pathlib.Path) -> None:
    kir = kernel_ir(tmp_path, "import numpy as np\ndef k(a, b, out):\n    out[:] = a // b\n", VEC, ["out"])
    a = np.array([1.0, -1.0, 7.5, -7.5, 0.3, 5.0, 0.0, 1.0])
    b = np.array([0.1, 0.1, 2.0, 2.0, 0.1, -0.7, 3.0, np.inf])
    out = np.zeros(N)
    run_c(emit_c(kir, fn_name="k"), tmp_path, [a, b, out])
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(out, a // b)


# Reproducer: np.maximum.accumulate propagates NaN, the running-max lowering dropped it after the first NaN
@pytest.mark.parametrize("ufunc", ["maximum", "minimum"])
def test_running_extreme_propagates_nan(ufunc: str, tmp_path: pathlib.Path) -> None:
    body = f"import numpy as np\ndef k(a, out):\n    out[:] = np.{ufunc}.accumulate(a)\n"
    kir = kernel_ir(tmp_path, body, {"a": "(N,)", "out": "(N,)"}, ["out"])
    a = np.array([1.0, 3.0, np.nan, 2.0, 5.0, -4.0, 0.0, 9.0])
    out = np.zeros(N)
    run_c(emit_c(kir, fn_name="k"), tmp_path, [a, out])
    np.testing.assert_array_equal(out, getattr(np, ufunc).accumulate(a))


# Reproducer: np.cumsum(a, dtype=...) / out=... was lowered as a plain cumsum, the keyword silently dropped
@pytest.mark.parametrize("kw", ["dtype=np.float32", "out=out"])
def test_cumsum_refuses_dtype_and_out(kw: str, tmp_path: pathlib.Path) -> None:
    body = f"import numpy as np\ndef k(a, out):\n    out[:] = np.cumsum(a, {kw})\n"
    with pytest.raises(NotImplementedError, match="not supported"):
        emit_c(kernel_ir(tmp_path, body, {"a": "(N,)", "out": "(N,)"}, ["out"]), fn_name="k")


# Reproducer: np.pad(a2d, (1, 2)) is before=1 / after=2 on every axis, it was read as per-axis (1, 1), (2, 2)
def test_flat_pad_pair_applies_to_every_axis(tmp_path: pathlib.Path) -> None:
    body = "import numpy as np\ndef k(a, out):\n    p = np.pad(a, (1, 2))\n    out[:] = p\n"
    arrays = {"a": "(N, N)", "out": "(N + 3, N + 3)"}
    kir = kernel_ir(tmp_path, body, arrays, ["out"])
    a = np.arange(N * N, dtype=np.float64).reshape(N, N) + 1.0
    out = np.zeros((N + 3, N + 3))
    run_c(emit_c(kir, fn_name="k"), tmp_path, [a, out])
    np.testing.assert_array_equal(out, np.pad(a, (1, 2)))


# Reproducer: np.pad(a, 1, mode=<non-literal>) silently became mode="constant"
def test_pad_mode_must_be_a_literal() -> None:
    call = ast.parse("np.pad(a, 1, mode=m)", mode="eval").body
    assert isinstance(call, ast.Call)
    with pytest.raises(NotImplementedError, match="string literal"):
        pad_mode_str(call.args, call.keywords)


# Reproducer: x[1:-1] on an axis of unknown length got extent ``-1 - 1`` (the parser makes -1 a UnaryOp)
def test_negative_slice_bound_declines_without_axis_length() -> None:
    neg = ast.parse("x[1:-1]", mode="eval").body
    assert isinstance(neg, ast.Subscript) and isinstance(neg.slice, ast.Slice)
    assert resolve_negative(neg.slice.upper, None) is None  # type: ignore[arg-type]
    assert slice_count(neg.slice, None) is None


# Reproducer: the third positional of np.histogram is ``range``, it was read as ``lo`` (with the 4th as ``hi``)
@pytest.mark.parametrize("rng", ["(0.0, 1.0)", "[0.0, 1.0]"], ids=["positional", "keyword-list"])
def test_histogram_honours_range(rng: str, tmp_path: pathlib.Path) -> None:
    call = f"np.histogram(a, 4, {rng})" if rng == "(0.0, 1.0)" else f"np.histogram(a, 4, range={rng})"
    body = f"import numpy as np\ndef k(a, out):\n    h = {call}[0]\n    out[:] = h\n"
    kir = kernel_ir(tmp_path, body, {"a": "(N,)", "out": "(4,)"}, ["out"])
    a = np.array([-2.0, 0.1, 0.3, 0.6, 0.9, 1.0, 1.5, 0.45])
    out = np.zeros(4)
    run_c(emit_c(kir, fn_name="k"), tmp_path, [a, out])
    np.testing.assert_array_equal(out, np.histogram(a, 4, (0.0, 1.0))[0])


# Reproducer: np.histogram(a, 4, weights=w * 2) dropped the non-Name weights and counted every sample as 1
@pytest.mark.parametrize("extra", ["weights=a * 2.0", "density=False", "bogus=1"])
def test_histogram_refuses_unlowered_forms(extra: str, tmp_path: pathlib.Path) -> None:
    body = f"import numpy as np\ndef k(a, out):\n    out[:] = np.histogram(a, 4, {extra})[0]\n"
    with pytest.raises(NotImplementedError, match="np.histogram"):
        emit_c(kernel_ir(tmp_path, body, {"a": "(N,)", "out": "(4,)"}, ["out"]), fn_name="k")


# Reproducer: two np.linalg.det calls on different sizes shared one fixed ``__det_aw`` buffer
def test_two_dets_get_two_work_buffers(tmp_path: pathlib.Path) -> None:
    body = (
        "import numpy as np\ndef k(a, b, out):\n    d1 = np.linalg.det(a)\n    d2 = np.linalg.det(b)\n"
        "    out[0] = d1\n    out[1] = d2\n"
    )
    arrays = {"a": "(5, 5)", "b": "(3, 3)", "out": "(2,)"}
    src = emit_c(kernel_ir(tmp_path, body, arrays, ["out"]), fn_name="k")
    assert len(set(re.findall(r"__det_aw\d+", src))) == 2


# Reproducer: two np.median calls on different sizes shared one fixed ``__md_buf`` buffer
def test_two_medians_get_two_scratch_buffers(tmp_path: pathlib.Path) -> None:
    body = (
        "import numpy as np\ndef k(a, b, out):\n    m1 = np.median(a)\n    m2 = np.median(b)\n"
        "    out[0] = m1\n    out[1] = m2\n"
    )
    arrays = {"a": "(8,)", "b": "(3,)", "out": "(2,)"}
    src = emit_c(kernel_ir(tmp_path, body, arrays, ["out"]), fn_name="k")
    assert len(set(re.findall(r"__md_buf\d+", src))) == 2


CARRIED_PLUS_REDUCTION = """import numpy as np
def k(a, b, c, out):
    prev = 0.0
    acc = 0.0
    for i in range(N):
        b[i] = prev
        prev = a[i]
        acc += a[i]
    for j in range(N):
        c[j] = a[j] * 2.0
    out[0] = acc
"""

PLAIN_REDUCTION = """import numpy as np
def k(a, b, c, out):
    acc = 0.0
    for i in range(N):
        acc += a[i]
    for j in range(N):
        b[j] = a[j] * 2.0
        c[j] = a[j]
    out[0] = acc
"""

OMP_ARRAYS = {"a": "(N,)", "b": "(N,)", "c": "(N,)", "out": "(1,)"}


# Reproducer: ``b[i] = prev; prev = a[i]; acc += a[i]`` got ``reduction(+:acc) private(prev)``, racing on the lag
def test_reduction_loop_with_a_carried_scalar_stays_serial(tmp_path: pathlib.Path) -> None:
    src = emit_c_omp(kernel_ir(tmp_path, CARRIED_PLUS_REDUCTION, OMP_ARRAYS, ["b", "c", "out"]), fn_name="k")
    assert "reduction(" not in src
    assert src.count("#pragma omp parallel for") == 1  # only the independent ``c[j]`` loop


def test_plain_reduction_loop_keeps_its_pragma(tmp_path: pathlib.Path) -> None:
    src = emit_c_omp(kernel_ir(tmp_path, PLAIN_REDUCTION, OMP_ARRAYS, ["b", "c", "out"]), fn_name="k")
    assert "reduction(+:acc)" in src


BRANCH_DEFINED_TEMP = """import numpy as np
def k(a, b, c, out):
    acc = 0.0
    for i in range(N):
        if a[i] > 0.0:
            t = a[i]
        else:
            t = -a[i]
        acc += t
    for j in range(N):
        b[j] = a[j] * 2.0
        c[j] = a[j]
    out[0] = acc
"""


def test_reduction_loop_whose_temp_is_set_on_both_branches_keeps_its_pragma(tmp_path: pathlib.Path) -> None:
    """The carried-scalar check must see ``t`` bound on every path (``if``/``else``) before ``acc += t`` reads it,
    else every reduction with a branch-defined temp (triangle_count's ``lookup_begin``) loses its clause."""
    src = emit_c_omp(kernel_ir(tmp_path, BRANCH_DEFINED_TEMP, OMP_ARRAYS, ["b", "c", "out"]), fn_name="k")
    assert "reduction(+:acc) private(t)" in src


# Reproducer: x[:N + 2] on an axis of length N got extent ``N + 2`` (numpy clamps it to N), reading and writing past the end
@pytest.mark.parametrize(
    ("source", "length"), [("x[:N + 2]", "N"), ("x[1:N + 2]", "N"), ("x[:5]", "3")], ids=["end", "offset", "constant"]
)
def test_slice_count_refuses_a_bound_past_the_axis(source: str, length: str) -> None:
    sub = ast.parse(source, mode="eval").body
    assert isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Slice)
    with pytest.raises(NotImplementedError, match="past the end"):
        slice_count(sub.slice, ast.parse(length, mode="eval").body)


def test_sum_over_a_slice_past_the_end_is_refused(tmp_path: pathlib.Path) -> None:
    body = "import numpy as np\ndef k(a, out):\n    out[0] = np.sum(a[:N + 2])\n"
    with pytest.raises(NotImplementedError, match="past the end"):
        emit_c(kernel_ir(tmp_path, body, {"a": "(N,)", "out": "(N,)"}, ["out"]), fn_name="k")
