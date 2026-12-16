# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``tuple(v for _ in range(K))`` must fold to a literal tuple before it reaches the emitter."""

import ast

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_c.emit import emit_c
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from hpcagent_bench.translators.numpyto_common.lowering import lower
from tests.translators import op_oracle
from tests.translators.op_oracle import run_op

AS_TUPLE = (
    "def _as_tuple(value, dims):\n"
    " if isinstance(value, tuple):\n"
    "  return value\n"
    " return tuple(value for _ in range(dims))\n"
)


def kir_for(
    src: str,
    func: str,
    inputs: list[str],
    outputs: list[str],
    shapes: dict[str, str],
    syms: dict[str, int],
) -> KernelIR:
    """``parse_kernel`` against a throwaway source and bench_info through the real file-reading path."""
    return op_oracle.parse_source(src, func, inputs, outputs, shapes, syms)


def test_as_tuple_generator_folds_and_helper_vanishes() -> None:
    # ``_as_tuple`` has no C/Fortran ABI once it folds to a bare tuple return, so a correct fix does not emit it at all
    # -- it disappears into the call site.
    src = (
        "import numpy as np\n" + AS_TUPLE + "def f(x, k, out):\n"
        " stride = _as_tuple(k, 2)\n"
        " n = x.shape[0]\n"
        " for i in range(n):\n"
        "  out[i] = x[i] * stride[0] + x[i] * stride[1]\n"
    )
    kir = kir_for(src, "f", ["x", "k", "out"], ["out"], {"x": "(N,)", "out": "(N,)"}, {"N": 8})
    assert kir.helpers == []
    body = ast.unparse(kir.tree)
    assert "_as_tuple" not in body
    assert "for _ in range" not in body
    assert "isinstance" not in body
    assert "out[i] = x[i] * k + x[i] * k" in body


AS_LIST_SOURCE = (
    "import numpy as np\n"
    "def _as_list(value, dims):\n"
    " if isinstance(value, list):\n"
    "  return value\n"
    " items = [value for _ in range(dims)]\n"
    " return items\n"
    "def f(x, k, out):\n"
    " pad = _as_list(k, 2)\n"
    " out[0] = pad[0] + pad[1]\n"
)


@pytest.mark.parametrize(
    ("src", "x", "shapes", "syms", "out_shape", "tail", "gone"),
    [
        pytest.param(
            "import numpy as np\n" + AS_TUPLE + "def f(x, k, out):\n"
            " stride = _as_tuple(k, 2)\n"
            " n = x.shape[0]\n"
            " for i in range(n):\n"
            "  out[i] = x[i] * stride[0] + x[i] * stride[1]\n",
            np.linspace(-2.0, 3.0, 8, dtype=np.float64),
            {"x": "(N,)", "out": "(N,)"},
            {"N": 8},
            (8,),
            None,
            (),
            id="literal-count",
        ),
        # ``dims`` is not a bare literal here but ``x.ndim - 2`` -- the same "count derived from an operand's rank"
        # idiom as the ``(1,) * (x.ndim - 2)`` broadcast pad.
        pytest.param(
            "import numpy as np\n" + AS_TUPLE + "def f(x, k, out):\n"
            " pad = _as_tuple(k, x.ndim - 2)\n"
            " out[0] = pad[0] + pad[1]\n",
            np.zeros((4, 4, 4, 4), dtype=np.float64),
            {"x": "(N,M,P,Q)", "out": "(1,)"},
            {"N": 4, "M": 4, "P": 4, "Q": 4},
            (1,),
            "out[0] = k + k",
            (),
            id="count-derived-from-operand-rank",
        ),
        # Same helper shape, a list comprehension bound to a local instead of a bare generator handed straight to
        # ``tuple(...)`` -- the sibling form the corpus also uses.
        pytest.param(
            AS_LIST_SOURCE,
            np.zeros(4, dtype=np.float64),
            {"x": "(N,)", "out": "(1,)"},
            {"N": 4},
            (1,),
            "out[0] = k + k",
            ("_as_list", "for _ in range"),
            id="list-comprehension-sibling-form",
        ),
    ],
)
def test_as_tuple_generator_numeric_c_cpp_fortran(
    src: str,
    x: np.ndarray,
    shapes: dict[str, str],
    syms: dict[str, int],
    out_shape: tuple[int, ...],
    tail: str | None,
    gone: tuple[str, ...],
) -> None:
    if tail is not None:
        kir = kir_for(src, "f", ["x", "k", "out"], ["out"], shapes, syms)
        assert kir.helpers == []
        body = ast.unparse(kir.tree)
        assert body.endswith(tail)
        assert not [name for name in gone if name in body]
    res = run_op(src, "f", {"x": x, "k": 3}, {"out": out_shape}, syms, shapes=shapes, backends=("c", "cpp", "fortran"))
    assert res == {"c": "ok", "cpp": "ok", "fortran": "ok"}, res


def test_runtime_dims_declines_the_fold_and_still_refuses() -> None:
    # NEGATIVE case: ``dims`` is a genuine runtime scalar (not a literal, not derived from a known rank).
    src = "import numpy as np\n" + AS_TUPLE + "def f(x, k, n, out):\n stride = _as_tuple(k, n)\n out[0] = stride[0]\n"
    kir0 = kir_for(src, "f", ["x", "k", "n", "out"], ["out"], {"x": "(N,)", "out": "(1,)"}, {"N": 4})
    assert [h.kernel_name for h in kir0.helpers] == ["_as_tuple"]
    (helper,) = kir0.helpers
    # the generator is untouched -- no wrong-length unroll was guessed.
    assert "for _ in range(dims)" in ast.unparse(helper.tree)

    kir = lower(kir_for(src, "f", ["x", "k", "n", "out"], ["out"], {"x": "(N,)", "out": "(1,)"}, {"N": 4}))
    with pytest.raises(NotImplementedError, match="GeneratorExp"):
        emit_c(kir, fn_name="f")
