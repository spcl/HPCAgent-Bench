# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Numerical tests for less common intrinsics such as maximum, clip, where, flip, std and tanh."""

import json
import pathlib

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel
from hpcagent_bench.translators.numpyto_common.lowering import lower
from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran
from hpcagent_bench.translators.numpyto_fortran.intrinsics import renders_natively

# Reuse the standalone numerical oracle harness (build + run + numpy compare).
from tests.translators import op_oracle as oo

ALL = ("c", "cpp", "fortran", "numba")

# Backends that mis-lower a given edge, keyed to the deep-review finding so the gap is documented, not hidden.
NAN_SUPPRESS: dict[str, str] = {}


def skip_(status: dict[str, str], label: str) -> None:
    oo.assert_all_ok(status, label)


#: (label, source, inputs, out_shape, syms, shapes, skip_backends)
CASES = [
    # np.maximum / np.minimum: value + broadcast (no NaN) -- all backends must agree
    (
        "maximum_broadcast",
        "import numpy as np\ndef f(a, b, out):\n    out[:] = np.maximum(a, b)\n",
        {"a": np.array([-3.0, 5.0, 2.0, 9.0]), "b": np.array([1.0, 1.0, 1.0, 1.0])},
        (4,),
        {"N": 4},
        {"a": "(N,)", "b": "(N,)", "out": "(N,)"},
        {},
    ),
    (
        "minimum_broadcast",
        "import numpy as np\ndef f(a, b, out):\n    out[:] = np.minimum(a, b)\n",
        {"a": np.array([-3.0, 5.0, 2.0, 9.0]), "b": np.array([1.0, 1.0, 1.0, 1.0])},
        (4,),
        {"N": 4},
        {"a": "(N,)", "b": "(N,)", "out": "(N,)"},
        {},
    ),
    # np.maximum with NaN in the data -- numpy PROPAGATES; fmax/fmin/Fortran MAX do not
    (
        "maximum_nan_propagation",
        "import numpy as np\ndef f(a, b, out):\n    out[:] = np.maximum(a, b)\n",
        {"a": np.array([1.0, np.nan, 2.0, np.nan]), "b": np.array([0.0, 1.0, np.nan, np.nan])},
        (4,),
        {"N": 4},
        {"a": "(N,)", "b": "(N,)", "out": "(N,)"},
        NAN_SUPPRESS,
    ),
    # np.clip: in-range + clamp both ends (clip = maximum(minimum))
    (
        "clip_bounds",
        "import numpy as np\ndef f(a, out):\n    out[:] = np.clip(a, 0.0, 5.0)\n",
        {"a": np.array([-2.0, 0.0, 3.0, 5.0, 9.0])},
        (5,),
        {"N": 5},
        {"a": "(N,)", "out": "(N,)"},
        {},
    ),
    # np.where: elementwise select (mandelbrot / go_fast idiom)
    (
        "where_select",
        "import numpy as np\ndef f(a, b, out):\n    out[:] = np.where(a > b, a, b)\n",
        {"a": np.array([1.0, 4.0, -1.0, 7.0]), "b": np.array([2.0, 2.0, 2.0, 2.0])},
        (4,),
        {"N": 4},
        {"a": "(N,)", "b": "(N,)", "out": "(N,)"},
        {},
    ),
    # -- np.flip: full reverse (channel_flow / cavity idiom).
    (
        "flip_reverse",
        "import numpy as np\ndef f(a, out):\n    out[:] = np.flip(a)\n",
        {"a": np.array([1.0, 2.0, 3.0, 4.0, 5.0])},
        (5,),
        {"N": 5},
        {"a": "(N,)", "out": "(N,)"},
        {},
    ),
    # np.std (ddof=0 default): srad/azimint statistic
    (
        "std_default",
        "import numpy as np\ndef f(a, out):\n    out[0] = np.std(a)\n",
        {"a": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])},
        (1,),
        {"N": 6},
        {"a": "(N,)", "out": "(1,)"},
        {},
    ),
    # np.tanh: transcendental (deep_learning / activation)
    (
        "tanh_elementwise",
        "import numpy as np\ndef f(a, out):\n    out[:] = np.tanh(a)\n",
        {"a": np.array([-2.0, -0.5, 0.0, 0.5, 2.0])},
        (5,),
        {"N": 5},
        {"a": "(N,)", "out": "(N,)"},
        {},
    ),
    # -- np.round on exact halves -- numpy is half-to-EVEN.
    (
        "round_half_even",
        "import numpy as np\ndef f(a, out):\n    out[:] = np.round(a)\n",
        {"a": np.array([0.5, 1.5, 2.5, 3.5, -0.5, -2.5])},
        (6,),
        {"N": 6},
        {"a": "(N,)", "out": "(N,)"},
        {},
    ),
    # -- np.floor: numpy returns FLOAT; finite values round-trip on every backend (the integer- intrinsic overflow,
    # review emit.py:53, only bites +/-inf / |x|>=2^63, not exercised here).
    (
        "floor_finite",
        "import numpy as np\ndef f(a, out):\n    out[:] = np.floor(a)\n",
        {"a": np.array([-1.5, -0.1, 0.9, 2.5, 3.0])},
        (5,),
        {"N": 5},
        {"a": "(N,)", "out": "(N,)"},
        {},
    ),
    # np.sign: value + NaN -- numpy sign(nan)=nan, C (x>0)-(x<0) gives 0
    (
        "sign_with_nan",
        "import numpy as np\ndef f(a, out):\n    out[:] = np.sign(a)\n",
        {"a": np.array([-3.0, 0.0, 4.0, np.nan])},
        (4,),
        {"N": 4},
        {"a": "(N,)", "out": "(N,)"},
        {},
    ),
    # -- np.argmax: 0-based index.
    (
        "argmax_index",
        "import numpy as np\ndef f(a, out):\n    out[0] = np.argmax(a)\n",
        {"a": np.array([3.0, 9.0, 1.0, 9.0, 2.0])},
        (1,),
        {"N": 5},
        {"a": "(N,)", "out": "(1,)"},
        {},
    ),
]


@pytest.mark.parametrize(
    ("label", "src", "inputs", "out_shape", "syms", "shapes", "skip"), CASES, ids=[c[0] for c in CASES]
)
def test_weird_intrinsic_matches_numpy(
    label: str,
    src: str,
    inputs: dict[str, np.ndarray],
    out_shape: tuple[int],
    syms: dict[str, int],
    shapes: dict[str, str],
    skip: dict[str, str],
) -> None:
    """Each weird-intrinsic kernel must match numpy on every backend that does not carry a documented lowering gap
    (skip_backends)."""
    oo.native()
    out_name = "out"
    status = oo.run_op(src, "f", inputs, {out_name: out_shape}, syms, shapes=shapes, backends=ALL, skip_backends=skip)
    skip_(status, label)


# Dtype-sensitive edges (int64 width, float32 precision).


def test_float_floor_division() -> None:
    """``a // b`` on FLOAT operands is ``floor(a / b)`` (numpy floor_divide)."""
    oo.native()
    src = "import numpy as np\ndef f(a, b, out):\n    out[:] = a // b\n"
    status = oo.run_op(
        src,
        "f",
        {"a": np.array([7.5, -7.5, 7.0, 10.0]), "b": np.array([2.0, 2.0, 3.0, 4.0])},
        {"out": (4,)},
        {"N": 4},
        shapes={"a": "(N,)", "b": "(N,)", "out": "(N,)"},
        backends=ALL,
    )
    skip_(status, "float_floor_division")


def test_float32_transcendental_precision() -> None:
    oo.native()
    src = "import numpy as np\ndef f(a, out):\n    out[:] = np.sqrt(a) * 0.1\n"
    status = oo.run_op(
        src,
        "f",
        {"a": np.array([1.1, 2.2, 3.3, 0.7, 5.5], dtype=np.float32)},
        {"out": (5,)},
        {"N": 5},
        shapes={"a": "(N,)", "out": "(N,)"},
        backends=ALL,
        dtypes={"a": "float32", "out": "float32"},
    )
    skip_(status, "float32_transcendental_precision")


def test_storage_only_kernel_types_fortran_literals_in_its_compute_float(tmp_path: pathlib.Path) -> None:
    """A bf16 ABI computes in float32: a double literal would not even compile against the elemental demote helper."""
    src = tmp_path / "f_numpy.py"
    src.write_text("import numpy as np\ndef f(a, out):\n    out[:] = np.tanh(a) * 0.1\n")
    bench_info = tmp_path / "bi.json"
    shapes = {"a": "(N,)", "out": "(N,)"}
    bench_info.write_text(
        json.dumps(oo.bench_info_("f", ["a"], ["out"], shapes, {"N": 4}, dict.fromkeys(shapes, "bf16")))
    )
    emitted = emit_fortran(lower(parse_kernel(src, bench_info), native_call=renders_natively), fn_name="f")
    assert "0.1_c_float" in emitted


@pytest.mark.parametrize(
    ("left", "right", "result", "a", "b", "batched"),
    [
        ("int32", "int64", "int64", [[2, 3], [5, 7]], [[3_000_000_000, 1], [1, 4_000_000_000]], False),
        ("uint8", "int8", "int16", [[200, 100], [1, 2]], [[100, -100], [3, 4]], False),
        (
            "int32",
            "int64",
            "int64",
            [[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
            [[[3_000_000_000, 1], [1, 4_000_000_000]]] * 2,
            True,
        ),
    ],
    ids=["left-narrower", "neither-operand-holds-the-result", "batched"],
)
def test_mixed_width_integer_matmul(left: str, right: str, result: str, a: list, b: list, batched: bool) -> None:
    """``a @ b`` accumulates in numpy's result dtype: at the left operand's, the wide products wrap."""
    oo.native()
    n = 2
    rank = 3 if batched else 2
    shape = "(" + ", ".join(["N"] * rank) + ")"
    src = "out[:] = a @ b" if not batched else "t = a @ b\n    out[:] = t"
    status = oo.run_op(
        f"import numpy as np\ndef f(a, b, out):\n    {src}\n",
        "f",
        {"a": np.array(a, dtype=left), "b": np.array(b, dtype=right)},
        {"out": (n,) * rank},
        {"N": n},
        shapes={"a": shape, "b": shape, "out": shape},
        backends=("numba",) if batched else ALL,
        dtypes={"a": left, "b": right, "out": result},
    )
    skip_(status, "mixed_width_integer_matmul")


def test_complex_dot_no_conjugation() -> None:
    """A rank-1 ``a @ b`` on COMPLEX operands is ``sum(a*b)`` -- numpy dot / matmul do NOT conjugate."""
    oo.native()
    src = "import numpy as np\ndef f(a, b, out):\n    out[0] = a @ b\n"
    a = np.array([1 + 2j, 3 - 1j, -2 + 4j, 0.5 + 0.5j], dtype=np.complex128)
    b = np.array([2 - 1j, 1 + 1j, 3 + 2j, -1 + 0.5j], dtype=np.complex128)
    status = oo.run_op(
        src,
        "f",
        {"a": a, "b": b},
        {"out": (1,)},
        {"N": 4},
        shapes={"a": "(N,)", "b": "(N,)", "out": "(1,)"},
        backends=ALL,
        dtypes={"out": "complex128"},
    )
    skip_(status, "complex_dot_no_conjugation")


def test_signed_right_shift_arithmetic() -> None:
    """``x >> n`` on a SIGNED int64 is ARITHMETIC (sign-preserving) in numpy."""
    oo.native()
    src = "import numpy as np\ndef f(a, out):\n    out[:] = a >> 2\n"
    status = oo.run_op(
        src,
        "f",
        {"a": np.array([-8, -1, -100, 17, 1024], dtype=np.int64)},
        {"out": (5,)},
        {"N": 5},
        shapes={"a": "(N,)", "out": "(N,)"},
        backends=ALL,
        dtypes={"a": "int64", "out": "int64"},
    )
    skip_(status, "signed_right_shift_arithmetic")


@pytest.mark.parametrize(
    ("src", "inputs", "dtypes"),
    [
        pytest.param(
            "import numpy as np\ndef f(a, out):\n    out[0] = int(a[0])\n",
            {"a": np.array([3_000_000_000.0])},
            {"out": "int64"},
            id="int-cast-past-2-31",
        ),
        pytest.param(
            "import numpy as np\ndef f(a, out):\n    out[0] = abs(a[0])\n",
            {"a": np.array([-3_000_000_000], dtype=np.int64)},
            {"a": "int64", "out": "int64"},
            id="abs-of-large-magnitude",
        ),
        pytest.param(
            "import numpy as np\ndef f(a, b, out):\n    out[:] = a // b\n",
            {
                "a": np.array([1099511627776, 1099511627777, -1099511627776, 999999999999], dtype=np.int64),
                "b": np.array([7, 7, 7, 3], dtype=np.int64),
            },
            {"a": "int64", "b": "int64", "out": "int64"},
            id="floor-division-precision",
        ),
    ],
)
def test_int64_floor_division_precision(src: str, inputs: dict[str, np.ndarray], dtypes: dict[str, str]) -> None:
    """Values beyond 2^31 stay 64-bit."""
    oo.native()
    n = len(inputs["a"])
    status = oo.run_op(
        src,
        "f",
        inputs,
        {"out": (n,)},
        {"N": n},
        shapes={name: "(N,)" for name in (*inputs, "out")},
        backends=ALL,
        dtypes=dtypes,
    )
    skip_(status, "int64_beyond_2_31")
