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
def test_fortran_symbolic_section_bound_is_clamped(tmp_path: pathlib.Path) -> None:
    src = fortran_with_tail(tmp_path, "out[0] = np.sum(a[:N + 3])", {"a": "(N,)", "out": "(N,)"})
    assert "min(int(" in src  # the bound is clamped to the dimension
    a, out = np.arange(1.0, N + 1), np.zeros(N)
    run_fortran(src, tmp_path, [a, out])
    assert out[0] == a.sum()
