# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Numerical checks for four numpy ops added to the native translators."""

import shutil

import numpy as np
import pytest

from tests.translators.op_oracle import run_op

# The ops under test are native-only lowerings, so restrict to the compiled backends; a legitimately skipping fortran
# (no gfortran) is accepted.
NATIVE = ("c", "cpp", "fortran")

#: The only skip a first-party backend may report.
NO_COMPILER = "skip:no-compiler"


def ok_(res: dict[str, str]) -> tuple[bool, dict[str, str]]:
    """True iff every backend ran or legitimately skipped, and at least one backend actually ran."""
    for backend in ("c", "cpp", "fortran"):
        status = res.get(backend)
        if status is not None and status not in ("ok", NO_COMPILER):
            return False, res
    return (all(v == "ok" or v.startswith("skip") for v in res.values()) and any(v == "ok" for v in res.values())), res


# np.sort / np.argsort


def sort_cases() -> list[object]:
    """``(src, inputs, outputs, symbols, shapes, dtypes)`` of each sort case, as pytest params."""
    rng = np.random.default_rng(3)
    ranked = rng.standard_normal((4, 7))
    ranked[1, 3] = np.nan
    ranked[2, [1, 4, 5]] = 0.5
    matrix = {"a": "(M, N)", "out": "(M, N)", "idx": "(M, N)"}
    return [
        # ``out[:] = np.sort(a)`` on a random unsorted 1-D array (ascending)
        pytest.param(
            "import numpy as np\ndef f(a, out):\n    out[:] = np.sort(a)\n",
            np.random.default_rng(0).standard_normal(9),
            {"out": (9,)},
            {"N": 9},
            {"a": "(N,)", "out": "(N,)"},
            None,
            id="1d",
        ),
        # ``np.sort`` / stable ``np.argsort`` of each row of a 2-D array, through expression operands: a NaN sorts last
        # and repeated keys keep their index order
        pytest.param(
            "import numpy as np\ndef f(a, out, idx):\n    out[:] = -np.sort(-a, axis=1)\n"
            "    idx[:] = np.argsort(a * 2.0, axis=-1, kind='stable') * 1.0\n",
            ranked,
            {"out": (4, 7), "idx": (4, 7)},
            {"M": 4, "N": 7},
            matrix,
            None,
            id="last_axis",
        ),
        # int64 keys with repeats: an integer key has no NaN test (C's ``isnan`` and Fortran's ``ieee_is_nan`` refuse
        # one), and the long integer helper names stay inside Fortran's 132 columns
        pytest.param(
            "import numpy as np\ndef f(a, out, idx):\n    out[:] = np.sort(a, axis=1)\n"
            "    idx[:] = np.argsort(a, axis=1, kind='stable')\n",
            np.array([[5, 1, 3, 1, 9, 3], [2, 2, 0, 7, 0, 4]], dtype=np.int64),
            {"out": (2, 6), "idx": (2, 6)},
            {"M": 2, "N": 6},
            matrix,
            {"a": "int64", "out": "int64", "idx": "int64"},
            id="integer_keys",
        ),
    ]


@pytest.mark.parametrize(("src", "a", "outputs", "symbols", "shapes", "dtypes"), sort_cases())
def test_sort_1d(
    src: str,
    a: np.ndarray,
    outputs: dict[str, tuple[int, ...]],
    symbols: dict[str, int],
    shapes: dict[str, str],
    dtypes: dict[str, str] | None,
) -> None:
    res = run_op(src, "f", {"a": a}, outputs, symbols, shapes=shapes, dtypes=dtypes, backends=NATIVE)
    if dtypes is not None and shutil.which("gfortran"):
        assert res.get("fortran") == "ok", res
    ok, r = ok_(res)
    assert ok, r


# np.maximum/minimum.accumulate (running max / min prefix scan)


def test_cummax_cummin() -> None:
    """``out[:] = np.maximum.accumulate(a)`` and the ``minimum`` running-min counterpart -- 1-D prefix scans over a
    random array."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal(8)
    for op in ("maximum", "minimum"):
        src = f"import numpy as np\ndef f(a, out):\n    out[:] = np.{op}.accumulate(a)\n"
        res = run_op(src, "f", {"a": a}, {"out": (8,)}, {"N": 8}, shapes={"a": "(N,)", "out": "(N,)"}, backends=NATIVE)
        ok, r = ok_(res)
        assert ok, (op, r)


# np.<ufunc>.reduce (axis=None full reduction) a nest extractor emits an explicit ``axis=None`` (or a tuple axis) form.


def test_ufunc_reduce() -> None:
    rng = np.random.default_rng(2)
    # [0.5, 1.5]: keeps the multiply-reduce product well-scaled and gives the boolean masks below a genuine mix of True
    # / False at threshold 1.0.
    a = rng.random((3, 4)) + 0.5
    for op in ("add", "multiply", "maximum", "minimum"):
        src = f"import numpy as np\ndef f(a, out):\n    out[0] = np.{op}.reduce(a, axis=None)\n"
        res = run_op(
            src, "f", {"a": a}, {"out": (1,)}, {"M": 3, "N": 4}, shapes={"a": "(M, N)", "out": "(1,)"}, backends=NATIVE
        )
        ok, r = ok_(res)
        assert ok, (op, r)
    # logical_and.reduce -> np.all, logical_or.reduce -> np.any over a boolean array (the mask is built inside so no
    # bool INPUT dtype is needed).
    for op in ("logical_and", "logical_or"):
        src = f"import numpy as np\ndef f(a, out):\n    m = a > 1.0\n    out[0] = np.{op}.reduce(m, axis=None)\n"
        res = run_op(
            src, "f", {"a": a}, {"out": (1,)}, {"M": 3, "N": 4}, shapes={"a": "(M, N)", "out": "(1,)"}, backends=NATIVE
        )
        ok, r = ok_(res)
        assert ok, (op, r)


# np.fft.fft / np.fft.ifft with norm= Complex in/out; native-only because the python-backend fft loop hardcodes the
# 'backward' convention (ignores norm), which would silently mis-scale.


@pytest.mark.parametrize("norm", ["forward", "ortho"])
def test_fft_ifft_norm(norm: str) -> None:
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(6) + 1j * rng.standard_normal(6)).astype(np.complex128)
    for spec in (f"np.fft.ifft(x, norm='{norm}')", f"np.fft.fft(x, norm='{norm}')"):
        src = f"import numpy as np\ndef f(x, out):\n    out[:] = {spec}\n"
        res = run_op(
            src,
            "f",
            {"x": x},
            {"out": (6,)},
            {"N": 6},
            shapes={"x": "(N,)", "out": "(N,)"},
            dtypes={"x": "complex128", "out": "complex128"},
            backends=NATIVE,
        )
        ok, r = ok_(res)
        assert ok, (spec, r)


# ScatterConflictCheck TAGCOUNT round-trip (int-array reduction) a nest extractor's scatter-conflict check emits
# `int(np.max(idx))` over an int64 index array to size the ownership buffer.


def test_scatter_conflict_check_tagcount() -> None:
    """The TAGCOUNT duplicate-count (`count == N - #distinct`, 0 iff a permutation) with an int64 index round-trips on
    every native backend."""
    idx = np.array([0, 2, 2, 5, 5, 5, 1, 9, 9], dtype=np.int64)  # 9 elems, 5 distinct -> 4
    src = (
        "import numpy as np\n"
        "def f(idx, cnt):\n"
        "    m = int(np.max(idx))\n"
        "    owner = np.full(m + 1, -1, np.int64)\n"
        "    for i in range(idx.shape[0]):\n"
        "        owner[idx[i]] = i\n"
        "    c = 0\n"
        "    for i in range(idx.shape[0]):\n"
        "        if owner[idx[i]] != i:\n"
        "            c += 1\n"
        "    cnt[0] = c\n"
    )
    res = run_op(
        src,
        "f",
        {"idx": idx},
        {"cnt": (1,)},
        {"N": 9},
        shapes={"idx": "(N,)", "cnt": "(1,)"},
        dtypes={"idx": "int64", "cnt": "int64"},
        backends=NATIVE,
    )
    # This guard exists ONLY for the Fortran int-reduction accumulator (a real accumulator makes the running-max
    # `merge(int, real)` a kind mismatch); c/cpp promote silently and would pass either way.
    if shutil.which("gfortran"):
        assert res.get("fortran") == "ok", res
    ok, r = ok_(res)
    assert ok, r
