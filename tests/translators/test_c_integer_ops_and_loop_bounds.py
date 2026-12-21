# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The C and C++ emitters: integer division and power agree with numpy, and a loop bound is read once."""

import pathlib
import subprocess
import warnings

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_c.emit import emit_c, emit_cpp
from tests.translators.test_translator_review_findings import N, kernel_ir, run_c

INT_MIN = -(2**63)
INT_CASES = [(7, 0), (-7, 0), (INT_MIN, -1), (7, -1), (-7, 2), (7, -2), (INT_MIN, 3), (9, 3)]
POW_CASES = [(3, 40), (2, 62), (-3, 41), (INT_MIN, 1), (7, 0)]


def int_ops_driver(include: str, entry: str) -> str:
    """A program printing ``a // b``, ``a % b`` and ``a ** e`` through the emitted prelude for the cases above."""
    cases = "".join(f"    row({a}LL, {b}LL);\n" for a, b in INT_CASES)
    pows = "".join(f'    printf("%lld\\n", (long long)__npb_int_pow({a}LL, {e}LL));\n' for a, e in POW_CASES)
    return (
        f"{include}\n#include <stdio.h>\n"
        "static void row(int64_t a, int64_t b) {\n"
        '    printf("%lld %lld\\n", (long long)int_floor(a, b), (long long)python_mod(a, b));\n'
        f"}}\n{entry}\n"
        f"int main(void) {{\n{cases}{pows}    return 0;\n}}\n"
    )


# Reproducer: integer ``//`` and ``%`` by zero (and INT64_MIN // -1) raised SIGFPE, ``**`` squared past its last bit
# (signed overflow, undefined); numpy gives 0 for the division by zero, wraps INT64_MIN // -1 and the power
@pytest.mark.parametrize("cpp", [False, True])
def test_integer_division_and_power_edge_cases(cpp: bool, tmp_path: pathlib.Path) -> None:
    kir = kernel_ir(
        tmp_path, "import numpy as np\ndef k(a, out):\n    out[:] = a\n", {"a": "(N,)", "out": "(N,)"}, ["out"]
    )
    src = emit_cpp(kir, fn_name="k") if cpp else emit_c(kir, fn_name="k")
    exe = tmp_path / "ops"
    (tmp_path / ("ops.cpp" if cpp else "ops.c")).write_text(int_ops_driver(src, ""))
    cc = ["g++", "-std=c++17"] if cpp else ["gcc"]
    subprocess.run(
        [
            *cc,
            "-O1",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-o",
            str(exe),
            str(tmp_path / ("ops.cpp" if cpp else "ops.c")),
            "-lm",
        ],
        check=True,
        capture_output=True,
    )
    lines = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.split("\n")
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = [f"{np.int64(a) // np.int64(b)} {np.int64(a) % np.int64(b)}" for a, b in INT_CASES]
        want += [str(np.int64(a) ** np.int64(e)) for a, e in POW_CASES]
    assert lines[: len(want)] == want


# Reproducer: ``range(n)`` is evaluated once in Python, C re-evaluated ``i < n`` after the body shrank ``n``
def test_range_bound_the_body_changes_is_read_once(tmp_path: pathlib.Path) -> None:
    body = (
        "import numpy as np\ndef k(out):\n    n = 6\n    for i in range(n):\n        n = n - 1\n"
        "        out[i] = 1.0\n    out[7] = n\n"
    )
    kir = kernel_ir(tmp_path, body, {"out": "(N,)"}, ["out"])
    out = np.zeros(N)
    run_c(emit_c(kir, fn_name="k"), tmp_path, [out])
    np.testing.assert_array_equal(out, [1, 1, 1, 1, 1, 1, 0, 0])
