# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Narrow-int arithmetic and the element width: what the backends do and do NOT reproduce."""

import numpy as np
import pytest

from tests.translators.op_oracle import assert_all_ok, run_op

NATIVE = ("c", "cpp", "fortran")


def run_(src: str, ins: dict[str, np.ndarray], outs: list[str], dtypes: dict[str, str], n: int) -> dict[str, str]:
    shapes = dict.fromkeys(list(ins) + list(outs), "(N,)")
    # Every case here overflows its element width on purpose: numpy's scalar ops wrap there and say so.
    with np.errstate(over="ignore"):
        return run_op(src, "f", ins, dict.fromkeys(outs, (n,)), {"N": n}, shapes=shapes, dtypes=dtypes, backends=NATIVE)


def test_int8_intermediate_overflow_wraps() -> None:
    # a + b overflows int8 (200 -> -56) BEFORE the floor-div, so wrapping changes the result.
    src = (
        "import numpy as np\ndef f(a, b, out):\n    for i in range(a.shape[0]):\n        out[i] = (a[i] + b[i]) // 2\n"
    )
    a = np.array([100, 60, -100, 127], dtype=np.int8)
    b = np.array([100, 60, -100, 1], dtype=np.int8)
    assert np.array_equal((a + b) // 2, np.array([-28, 120 // 2, 28, -64], dtype=np.int8))  # numpy anchor
    assert_all_ok(run_(src, {"a": a, "b": b}, ["out"], {"a": "int8", "b": "int8", "out": "int8"}, 4))


def test_unary_negation_of_int8_min_wraps() -> None:
    # -(-128) is -128 in int8, not 128 -- the unary op needs the same wrap as the binary ones.
    src = "import numpy as np\ndef f(m, out):\n    for i in range(m.shape[0]):\n        out[i] = -m[i]\n"
    m = np.array([-128, -1, 127], dtype=np.int8)
    assert_all_ok(run_(src, {"m": m}, ["out"], {"m": "int8", "out": "int8"}, 3))


def test_uint8_subtraction_wraps_modulo() -> None:
    src = "import numpy as np\ndef f(a, b, out):\n    for i in range(a.shape[0]):\n        out[i] = a[i] - b[i]\n"
    a = np.array([0, 5, 255], dtype=np.uint8)
    b = np.array([1, 10, 255], dtype=np.uint8)
    assert np.array_equal(a - b, np.array([255, 251, 0], dtype=np.uint8))  # numpy anchor
    assert_all_ok(run_(src, {"a": a, "b": b}, ["out"], {"a": "uint8", "b": "uint8", "out": "uint8"}, 3))


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [("uint8", [127, 125, 0]), ("uint16", [32767, 32765, 0])],
)
def test_unsigned_subtraction_wraps_before_floordiv(dtype: str, expected: list[int]) -> None:
    # Same values as test_uint8_subtraction_wraps_modulo, but the wrapped result feeds a NON-RING consumer (// 2), so a
    # missing wrap or a signed reinterpretation of the modulo-256 pattern (255 -> -1, which floor-divides to -1, not
    # numpy's unsigned 255 // 2 == 127) shows.
    src = (
        "import numpy as np\ndef f(a, b, out):\n    for i in range(a.shape[0]):\n        out[i] = (a[i] - b[i]) // 2\n"
    )
    a = np.array([0, 5, 255], dtype=dtype)
    b = np.array([1, 10, 255], dtype=dtype)
    assert np.array_equal((a - b) // 2, np.array(expected, dtype=dtype))  # numpy anchor
    assert_all_ok(run_(src, {"a": a, "b": b}, ["out"], {"a": dtype, "b": dtype, "out": dtype}, 3))


def test_int32_accumulator_wraps() -> None:
    src = "import numpy as np\ndef f(x, out):\n    for i in range(x.shape[0]):\n        out[i] = x[i] * x[i] + x[i]\n"
    x = np.array([2**15, 2**16, -(2**16), 3], dtype=np.int32)
    assert_all_ok(run_(src, {"x": x}, ["out"], {"x": "int32", "out": "int32"}, 4))


# ``**`` and ``<<`` overflow their own width exactly like ``*`` (``16 ** 2`` == 256 needs 9 bits, ``50 << 2`` == 200
# overflows signed int8), unlike ``//`` and ``%``, so they get the same re-wrap.
def test_int8_pow_wraps_before_floordiv() -> None:
    # 16 ** 2 = 256 -> wraps to 0; 20 ** 2 = 400 -> wraps to -112 (144 - 256); 3 ** 2 = 9 (in range).
    src = "import numpy as np\ndef f(x, out):\n    for i in range(x.shape[0]):\n        out[i] = (x[i] ** 2) // 3\n"
    x = np.array([16, 20, 3], dtype=np.int8)
    assert np.array_equal((x * x) // 3, np.array([0, -38, 3], dtype=np.int8))  # numpy anchor
    assert_all_ok(run_(src, {"x": x}, ["out"], {"x": "int8", "out": "int8"}, 3))


@pytest.mark.parametrize(
    ("dtype", "divisor", "values", "expected"),
    [
        # 50 << 2 = 200 -> wraps to -56; 60 << 2 = 240 -> wraps to -16; 70 << 2 = 280 -> wraps to 24.
        ("int8", 3, [50, 60, 70], [-19, -6, 8]),
        # 10000 << 2 = 40000, which overflows int16 (max 32767) and wraps negative.
        ("int16", 5, [10000, 3, -10000, 20000], [-5108, 2, 5107, 2892]),
    ],
)
def test_lshift_wraps_before_floordiv(dtype: str, divisor: int, values: list[int], expected: list[int]) -> None:
    src = f"import numpy as np\ndef f(x, out):\n    for i in range(x.shape[0]):\n        out[i] = (x[i] << 2) // {divisor}\n"
    x = np.array(values, dtype=dtype)
    assert np.array_equal((x << 2) // divisor, np.array(expected, dtype=dtype))  # numpy anchor
    assert_all_ok(run_(src, {"x": x}, ["out"], {"x": dtype, "out": dtype}, len(values)))


def test_int64_pow_and_lshift_are_not_wrapped() -> None:
    # int64 IS the compute width for both ops too; a wrap here would be a no-op at best.
    src_pow = "import numpy as np\ndef f(x, out):\n    for i in range(x.shape[0]):\n        out[i] = x[i] ** 2\n"
    src_shift = "import numpy as np\ndef f(x, out):\n    for i in range(x.shape[0]):\n        out[i] = x[i] << 3\n"
    x = np.array([2**20, 3, -(2**20)], dtype=np.int64)
    assert_all_ok(run_(src_pow, {"x": x}, ["out"], {"x": "int64", "out": "int64"}, 3))
    assert_all_ok(run_(src_shift, {"x": x}, ["out"], {"x": "int64", "out": "int64"}, 3))


# the wrap must NOT fire where numpy promotes


def int_src(args: str, body: str) -> str:
    """A one-loop kernel ``f(<args>, out)`` that stores ``body`` into ``out[i]``; the loop runs over ``a``."""
    return f"import numpy as np\ndef f({args}, out):\n    for i in range(a.shape[0]):\n        out[i] = {body}\n"


INT8_PAIR = np.array([100, 100], dtype=np.int8)
INT32_NUMERATORS = np.array([7, 9, 1, 5], dtype=np.int32)
INT32_DENOMINATORS = np.array([2, 2, 2, 2], dtype=np.int32)
INT8_TRIPLE = np.array([100, 50, -100], dtype=np.int8)
INT64_WIDE = np.array([100, 10**6], dtype=np.int64)


# numpy promotes or leaves these results as non-integers, so the wrap must NOT fire: ``anchor`` is (what numpy computes,
# the expected array) where the case has one.
@pytest.mark.parametrize(
    ("src", "ins", "dtypes", "n", "anchor"),
    [
        # numpy promotes int8 + int64 to int64, so the sum must NOT be truncated back to int8.
        pytest.param(
            int_src("a, w", "a[i] + w[i]"),
            {"a": INT8_PAIR, "w": INT64_WIDE},
            {"a": "int8", "w": "int64", "out": "int64"},
            2,
            (INT8_PAIR + INT64_WIDE, np.array([200, 1000100], dtype=np.int64)),
            id="mixed-narrow-and-wide-promotes",
        ),
        # `not x` yields a LOGICAL, not an integer.
        pytest.param(
            "import numpy as np\n"
            "def f(flag, x, out):\n"
            "    for i in range(x.shape[0]):\n"
            "        if not flag[i]:\n"
            "            out[i] = x[i]\n"
            "        else:\n"
            "            out[i] = 0\n",
            {"flag": np.array([0, 1, 0, 1], dtype=np.int32), "x": np.array([5, 6, 7, 8], dtype=np.int32)},
            {"flag": "int32", "x": "int32", "out": "int32"},
            4,
            None,
            id="logical-negation",
        ),
        # ``/`` on ints is REAL division in numpy, and the wrap must not cast the quotient back.
        pytest.param(
            int_src("a, b", "a[i] / b[i]"),
            {"a": INT32_NUMERATORS, "b": INT32_DENOMINATORS},
            {"a": "int32", "b": "int32", "out": "float64"},
            4,
            (INT32_NUMERATORS / INT32_DENOMINATORS, np.array([3.5, 4.5, 0.5, 2.5])),
            id="integer-true-division",
        ),
        # A call's result dtype is not derivable from the operand dtypes below it, so the wrap must not fire through
        # one.
        pytest.param(
            int_src("a", "int(a[i]) * 3"),
            {"a": INT8_TRIPLE},
            {"a": "int8", "out": "int64"},
            3,
            (np.array([int(x) * 3 for x in INT8_TRIPLE]), np.array([300, 150, -300])),
            id="call-result",
        ),
        # An int8 array combined with a float must compute (and stay) in floating point.
        pytest.param(
            int_src("a", "a[i] * 3.5"),
            {"a": np.array([100, 120], dtype=np.int8)},
            {"a": "int8", "out": "float64"},
            2,
            None,
            id="float-operand",
        ),
    ],
)
def test_mixed_narrow_and_wide_promotes_and_is_not_wrapped(
    src: str,
    ins: dict[str, np.ndarray],
    dtypes: dict[str, str],
    n: int,
    anchor: tuple[np.ndarray, np.ndarray] | None,
) -> None:
    if anchor is not None:
        assert np.array_equal(*anchor)  # numpy anchor
    assert_all_ok(run_(src, ins, ["out"], dtypes, n))
