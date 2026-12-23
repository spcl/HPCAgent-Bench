# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Fortran emitter: sections and partial indices follow numpy, and lowered-away calls stay loops."""

import ast
import ctypes
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran
from tests.translators.test_translator_review_findings import N, kernel_ir


def run_fortran(src: str, tmp_path: pathlib.Path, arrays: list[np.ndarray], n: int = N) -> None:
    """Compile ``src`` (``bind(C)`` symbol ``k``) with gfortran and call it as ``k(*arrays, n)``."""
    assert shutil.which("gfortran") is not None, "gfortran is not on PATH; the numeric checks need it"
    f90, so = tmp_path / "k.f90", tmp_path / "k.so"
    f90.write_text(src)
    subprocess.run(["gfortran", "-O1", "-shared", "-fPIC", "-o", str(so), str(f90)], check=True, capture_output=True)
    fn = ctypes.CDLL(str(so)).k
    fn.argtypes = [ctypes.c_void_p] * len(arrays) + [ctypes.c_int64]
    fn(*[a.ctypes.data_as(ctypes.c_void_p) for a in arrays], ctypes.c_int64(n))


def fortran_with_tail(tmp_path: pathlib.Path, tail: str, arrays: dict[str, str]) -> str:
    """The Fortran of a kernel whose lowered body gets the statement ``tail`` appended, as a pass that leaves a
    section or a partial index for the emitter would."""
    kir = kernel_ir(tmp_path, "import numpy as np\ndef k(a, out):\n    out[0] = 0.0\n", arrays, ["out"])
    kir.tree.body.append(ast.parse(tail).body[0])
    return emit_fortran(kir, fn_name="k")


# Reproducer: ``out[:] = a[-1]`` on a 2-D array asked ``SIZE(a, 1)`` of the one index given and added no ``:`` for the
# axis it left out, so the row was not selected (a compile error or a wrong size)
@pytest.mark.parametrize("index", ["-1", "1"])
def test_fortran_partial_index_takes_the_trailing_axes_whole(index: str, tmp_path: pathlib.Path) -> None:
    src = fortran_with_tail(tmp_path, f"out[:] = a[{index}]", {"a": "(N, N)", "out": "(N,)"})
    a, out = np.arange(N * N, dtype=np.float64).reshape(N, N), np.zeros(N)
    run_fortran(src, tmp_path, [a, out])
    np.testing.assert_array_equal(out, a[int(index)])


# Reproducer: ``a[:n + 2]`` was emitted as ``1:n + 2``, past the end where numpy clamps
def test_fortran_section_bound_past_the_axis_is_refused(tmp_path: pathlib.Path) -> None:
    with pytest.raises(NotImplementedError, match="not provably within an axis"):
        fortran_with_tail(tmp_path, "out[0] = np.sum(a[:N + 3])", {"a": "(N,)", "out": "(N,)"})


# A constant bound on a symbolic axis is unprovable, on a constant axis it is compared
def test_fortran_constant_section_bound_needs_a_long_enough_axis(tmp_path: pathlib.Path) -> None:
    src = fortran_with_tail(tmp_path, "out[0] = np.sum(a[:5])", {"a": "(8,)", "out": "(8,)"})
    assert ":5)" in src
    with pytest.raises(NotImplementedError, match="not provably within an axis"):
        fortran_with_tail(tmp_path, "out[0] = np.sum(a[:5])", {"a": "(N,)", "out": "(N,)"})


# Reproducer: integer ``//`` and ``%`` by zero (and ``// -1``) trapped with SIGFPE in the Fortran helpers; numpy gives 0
def test_fortran_integer_division_by_zero_is_zero(tmp_path: pathlib.Path) -> None:
    body = (
        "import numpy as np\ndef k(out):\n    zero = N - N\n    minus_one = zero - N // N\n"
        "    out[0] = N // zero\n    out[1] = N % zero\n    out[2] = N // minus_one\n    out[3] = N % minus_one\n"
        "    out[4] = (zero - N) // 3\n    out[5] = (zero - N) % 3\n"
    )
    src = emit_fortran(kernel_ir(tmp_path, body, {"out": "(6,)"}, ["out"]), fn_name="k")
    assert "npb_mod_i" in src and "npb_floordiv_i" in src
    out = np.zeros(6)
    run_fortran(src, tmp_path, [out])
    np.testing.assert_array_equal(out, [0, 0, -N, 0, -3, 1])


# Reproducer: ``a[:k]`` and ``a[k:]`` with a run-time ``k`` of -3 were emitted as ``1:k`` and ``k + 1:``, an empty
# section where numpy counts from the end
@pytest.mark.parametrize("section", ["a[:kk]", "a[kk:]"])
def test_fortran_run_time_section_bound_is_refused(section: str, tmp_path: pathlib.Path) -> None:
    kir = kernel_ir(
        tmp_path, "import numpy as np\ndef k(a, out):\n    out[0] = 0.0\n", {"a": "(N,)", "out": "(N,)"}, ["out"]
    )
    kir.tree.body.append(ast.parse("kk = N - N - 3").body[0])
    kir.tree.body.append(ast.parse(f"out[:] = {section}").body[0])
    with pytest.raises(NotImplementedError, match="not provably within an axis"):
        emit_fortran(kir, fn_name="k")
