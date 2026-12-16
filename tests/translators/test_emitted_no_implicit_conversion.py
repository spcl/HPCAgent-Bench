# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Emitted C and C++ compile with conversion diagnostics as errors."""

import pathlib
import shutil
import subprocess
import tempfile

import pytest

from hpcagent_bench import languages_build, languages_compilers
from hpcagent_bench.categories import Language
from tests.translators import native_tu as tu

#: Every conversion diagnostic, as errors. -Wsign-conversion is the one that actually fired (signed extent into size_t);
#: the rest are here so the gate covers the whole family rather than the one instance we happened to hit.
CONVERSION_FLAGS = [
    "-Wconversion",
    "-Wsign-conversion",
    "-Wfloat-conversion",
    "-Wdouble-promotion",
    "-Werror=conversion",
    "-Werror=sign-conversion",
    "-Werror=float-conversion",
    "-Werror=double-promotion",
]

#: Kernels chosen for the shapes they emit, not for coverage: a heap-allocating reduction over a symbolic extent (the
#: malloc/memset byte counts), a plain matmul, and a pure elementwise map.
KERNELS = [
    ("average_pooling_2d", "machine_learning/average_pooling_2d"),
    ("gemm", "scientific_computing/dense_linear_algebra/gemm"),
    ("relu", "machine_learning/relu"),
]


def numpy_py_for(rel: str) -> pathlib.Path:
    path: pathlib.Path = tu.REPO / "hpcagent_bench" / "benchmarks" / rel
    stem = rel.rsplit("/", 1)[-1]
    return path / f"{stem}_numpy.py"


def compile_probe(
    compiler: str, std: str, source: pathlib.Path, workdir: str, extra: list[str]
) -> subprocess.CompletedProcess[str]:
    """Syntax-only compile with every conversion diagnostic as an error."""
    lang = "cpp" if compiler.endswith("++") else "c"
    blas_compile, unused = languages_build.library_build_flags(lang, ["blas"])
    cmd = [compiler, std, "-fsyntax-only", *CONVERSION_FLAGS, *blas_compile, *extra, str(source)]
    return subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, check=False)


def assert_no_implicit_conversion(key: str, done: subprocess.CompletedProcess[str]) -> None:
    """Every kernel compiles clean under the conversion warnings."""
    assert done.returncode == 0, f"{key}: emitted code has an implicit conversion\n{done.stderr}"


@pytest.mark.parametrize(("key", "rel"), KERNELS)
def test_emitted_c_has_no_implicit_conversion(key: str, rel: str) -> None:
    if shutil.which("gcc") is None:
        pytest.skip("gcc not installed")
    numpy_py = numpy_py_for(rel)
    assert numpy_py.exists(), f"{numpy_py} is a committed reference and must exist"
    with tempfile.TemporaryDirectory() as d:
        tu.emit_source(key, numpy_py, "c", d)
        (src,) = pathlib.Path(d).glob("*_fp64.c")
        # -Wbad-function-cast is C-only and catches a function result cast away, which is the other way an implicit
        # conversion hides in C.
        done = compile_probe("gcc", languages_compilers.std_flag(Language.C), src, d, ["-Wbad-function-cast"])
    assert_no_implicit_conversion(key, done)


@pytest.mark.parametrize(("key", "rel"), KERNELS)
def test_emitted_cpp_has_no_implicit_conversion(key: str, rel: str) -> None:
    if shutil.which("g++") is None:
        pytest.skip("g++ not installed")
    numpy_py = numpy_py_for(rel)
    assert numpy_py.exists(), f"{numpy_py} is a committed reference and must exist"
    with tempfile.TemporaryDirectory() as d:
        tu.emit_cpp_source(key, numpy_py, d)
        (src,) = pathlib.Path(d).glob("*_fp64.cpp")
        done = compile_probe("g++", languages_compilers.std_flag(Language.CPP), src, d, [])
    assert_no_implicit_conversion(key, done)


def test_the_gate_fails_on_an_implicit_conversion() -> None:
    """The gate must reject code it is supposed to reject."""
    if shutil.which("gcc") is None:
        pytest.skip("gcc not installed")
    with tempfile.TemporaryDirectory() as d:
        bad = pathlib.Path(d) / "bad.c"
        bad.write_text(
            "#include <stdlib.h>\n"
            "void f(long n, double *out) {\n"
            "    void *p = malloc(n * sizeof(double));\n"  # long -> size_t
            "    out[0] = n;\n"  # long -> double
            "    free(p);\n"
            "}\n"
        )
        done = compile_probe("gcc", languages_compilers.std_flag(Language.C), bad, d, ["-Wbad-function-cast"])
    assert done.returncode != 0, "the conversion flags did not fire on deliberately bad code"
