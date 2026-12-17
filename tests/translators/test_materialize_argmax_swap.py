# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Native numerical checks for four lowering capabilities on C, C++ and Fortran."""

import numpy as np

from hpcagent_bench.translators.numpyto_common.lowering import lower
from tests.translators.op_oracle import assert_backends_ok, native, parse_source, run_op, run_return_op

NATIVE = ("c", "cpp", "fortran")


def lower_local_dtypes(
    src: str,
    func: str,
    shapes: dict[str, str],
    syms: dict[str, int],
    inputs: list[str],
    outputs: list[str],
    dtypes: dict[str, str],
) -> dict[str, str]:
    """Lower ``src`` through the C frontend and return the finalised ``local_dtypes`` table."""
    return dict(lower(parse_source(src, func, inputs, outputs, shapes, syms, dtypes)).local_dtypes)


def test_reduction_method_on_call_receiver() -> None:
    native()
    x = np.array([0.3, -2.5, 1.1, -0.7, 4.2, -3.9], dtype=np.float64)
    y = np.array([1.0, 0.5, -2.0, 3.3, -1.1, 0.8], dtype=np.float64)
    status = run_return_op(
        "import numpy as np\ndef f(x, y):\n    return np.abs(x - y).sum()\n",
        "f",
        {"x": x, "y": y},
        {"hpcagent_bench_ret0": (1,)},
        {"N": 6},
        shapes={"x": "(N,)", "y": "(N,)"},
        rtol=1e-6,
        atol=1e-6,
        backends=NATIVE,
    )
    assert_backends_ok(status, NATIVE, "abs(x-y).sum()")


def test_computed_index_call_in_subscript() -> None:
    native()
    # Distinct magnitudes -> the argmax has no tie (index 4, |4.2|).
    v = np.array([0.3, -2.5, 1.1, -0.7, 4.2, -3.9], dtype=np.float64)
    status = run_return_op(
        "import numpy as np\ndef f(v):\n    w = np.abs(v)\n    return v[np.argmax(w)]\n",
        "f",
        {"v": v},
        {"hpcagent_bench_ret0": (1,)},
        {"N": 6},
        shapes={"v": "(N,)"},
        rtol=1e-6,
        atol=1e-6,
        backends=NATIVE,
    )
    assert_backends_ok(status, NATIVE, "v[argmax(abs(v))]")


def test_argreduction_over_computed_operand() -> None:
    native()
    v = np.array([0.3, -2.5, 1.1, -0.7, 4.2, -3.9], dtype=np.float64)
    st_max = run_op(
        "import numpy as np\ndef f(v, out):\n    out[0] = np.argmax(np.abs(v))\n",
        "f",
        {"v": v},
        {"out": (1,)},
        {"N": 6},
        shapes={"v": "(N,)", "out": "(1,)"},
        dtypes={"out": "int64"},
        rtol=0,
        atol=0,
        backends=NATIVE,
    )
    assert_backends_ok(st_max, NATIVE, "idx = argmax(abs(v))")
    st_min = run_op(
        "import numpy as np\ndef f(v, out):\n    out[0] = np.argmin(v * v)\n",
        "f",
        {"v": v},
        {"out": (1,)},
        {"N": 6},
        shapes={"v": "(N,)", "out": "(1,)"},
        dtypes={"out": "int64"},
        rtol=0,
        atol=0,
        backends=NATIVE,
    )
    assert_backends_ok(st_min, NATIVE, "idx = argmin(v * v)")


def test_inloop_whole_array_swap() -> None:
    native()
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    status = run_op(
        "import numpy as np\n"
        "def f(x, y, ox, oy):\n"
        "    for _ in range(3):\n"
        "        x, y = y, x + y\n"
        "    ox[:] = x\n"
        "    oy[:] = y\n",
        "f",
        {"x": x, "y": y},
        {"ox": (4,), "oy": (4,)},
        {"N": 4},
        shapes={"x": "(N,)", "y": "(N,)", "ox": "(N,)", "oy": "(N,)"},
        rtol=1e-6,
        atol=1e-6,
        backends=NATIVE,
    )
    assert_backends_ok(status, NATIVE, "x, y = y, x + y")


def test_real_accessor_scalar_tagged_real() -> None:
    ld = lower_local_dtypes(
        "import numpy as np\ndef f(A, o):\n    d = A[0, 0].real\n    e = A[0, 0].imag\n    o[0] = d + e\n",
        "f",
        {"A": "(N, N)", "o": "(1,)"},
        {"N": 3},
        ["A"],
        ["o"],
        {"A": "complex128"},
    )
    assert ld.get("d") == "float64", f"d should be real, got {ld.get('d')!r}"
    assert ld.get("e") == "float64", f"e should be real, got {ld.get('e')!r}"
