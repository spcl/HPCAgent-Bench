# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``int_floor`` / ``int_ceil`` / ``python_mod`` prelude helpers (C and C++)."""

import math

import pytest

from hpcagent_bench.translators.numpyto_c.emit import C_HEADER, CPP_FOOTER, CPP_HEADER
from tests.translators.native_tu import build_run_c, have_gcc, have_gpp

# Sign matrix: same-sign, mixed-sign, exact division, and a unit divisor.
INT_PAIRS = [
    (7, 2),
    (-7, 2),
    (7, -2),
    (-7, -2),
    (8, 4),
    (-8, 4),
    (8, -4),
    (-8, -4),
    (1, 3),
    (-1, 3),
    (0, 5),
    (5 * 10**18, 6 * 10**18),
]
FLT_PAIRS = [(7.5, 2.0), (-7.5, 2.0), (7.5, -2.0), (-7.5, -2.0), (1.0, 0.25), (-1.0, 0.25)]


def driver() -> str:
    """A main() printing each helper's result, one value per line, in a fixed order."""
    lines = ["int main(void) {"]
    for a, b in INT_PAIRS:
        lines.append(f'    printf("%lld\\n", (long long)int_floor((int64_t){a}, (int64_t){b}));')
        lines.append(f'    printf("%lld\\n", (long long)int_ceil((int64_t){a}, (int64_t){b}));')
        lines.append(f'    printf("%lld\\n", (long long)python_mod((int64_t){a}, (int64_t){b}));')
    for a, b in FLT_PAIRS:
        lines.append(f'    printf("%.17g\\n", (double)int_floor({a!r}, {b!r}));')
        lines.append(f'    printf("%.17g\\n", (double)int_ceil({a!r}, {b!r}));')
        lines.append(f'    printf("%.17g\\n", (double)python_mod({a!r}, {b!r}));')
    lines.append("    return 0;\n}")
    return "\n".join(lines)


def expected_() -> list[float]:
    out = []
    for a, b in INT_PAIRS:
        out.append(float(a // b))
        out.append(float(-((-a) // b)))  # ceil-division, exact for either sign
        out.append(float(a % b))
    for a, b in FLT_PAIRS:
        out.append(math.floor(a / b))
        out.append(math.ceil(a / b))
        out.append(a % b)
    return out


def check(cpp: bool) -> None:
    src = (CPP_HEADER + CPP_FOOTER + "#include <cstdio>\n") if cpp else (C_HEADER + "#include <stdio.h>\n")
    run = build_run_c(src, driver(), cpp=cpp)
    assert run.returncode == 0, run.stderr
    got = [float(line) for line in run.stdout.split()]
    exp = expected_()
    assert len(got) == len(exp), f"{len(got)} values, expected {len(exp)}"
    for g, e in zip(got, exp, strict=False):
        assert g == pytest.approx(e), f"got {g}, expected {e}"


@pytest.mark.parametrize(
    "cpp",
    [pytest.param(False, marks=have_gcc, id="c"), pytest.param(True, marks=have_gpp, id="cpp")],
)
def test_division_helpers_match_python(cpp: bool) -> None:
    check(cpp=cpp)


# the _Generic association list must cover every dtype the corpus can reach `default:` is a silent catch-all: a type
# absent from the list does not fail to compile, it picks the INTEGER helper.
F16_DRIVER = """#include <stdio.h>
int main(void) {
    _Float16 a = 0.5f16, b = 0.25f16;
    printf("%.6f\\n", (double)int_floor(a, b));
    printf("%.6f\\n", (double)python_mod((_Float16)3.5f16, (_Float16)2.0f16));
    return 0;
}
"""

U64_DRIVER = """#include <stdio.h>
int main(void) {
    uint64_t a = (1ULL << 63) + 5, b = 2;
    printf("%llu\\n", (unsigned long long)int_floor(a, b));
    printf("%llu\\n", (unsigned long long)python_mod(a, b));
    printf("%llu\\n", (unsigned long long)int_ceil(a, b));
    return 0;
}
"""


@have_gcc
def test_float16_operands_take_the_floating_helper() -> None:
    run = build_run_c(C_HEADER, F16_DRIVER)
    # Assert the exit code first: the integer-helper path KILLS the process (SIGFPE, rc 136), and a test that only
    # parsed stdout would report a confusing IndexError instead of the real failure.
    assert run.returncode == 0, f"exit {run.returncode} (136 = SIGFPE):\n{run.stderr}"
    out = run.stdout.splitlines()
    assert float(out[0]) == 2.0, f"0.5 // 0.25 -> {out[0]}, expected numpy's 2.0"
    assert float(out[1]) == 1.5, f"3.5 % 2.0 -> {out[1]}, expected numpy's 1.5"


@have_gcc
def test_unsigned_operands_above_int64_max_are_not_reinterpreted_as_negative() -> None:
    """uint64 is integral, so the integer helper was type-correct but SIGNED: any value above INT64_MAX arrived
    negative."""
    a = (1 << 63) + 5
    run = build_run_c(C_HEADER, U64_DRIVER)
    assert run.returncode == 0, f"exit {run.returncode}:\n{run.stderr}"
    out = run.stdout.splitlines()
    assert int(out[0]) == a // 2, f"floor -> {out[0]}, expected {a // 2}"
    assert int(out[1]) == a % 2, f"mod -> {out[1]}, expected {a % 2}"
    assert int(out[2]) == -(-a // 2), f"ceil -> {out[2]}, expected {-(-a // 2)}"
