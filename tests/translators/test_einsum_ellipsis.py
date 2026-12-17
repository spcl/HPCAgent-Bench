# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``np.einsum`` with a ``...`` ellipsis: expand index letters from operand ranks, then contract."""

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_common.lib_nodes import expand_einsum_ellipsis
from tests.translators.op_oracle import assert_all_ok, run_op

NATIVE = ("c", "cpp", "fortran")


def test_expand_einsum_ellipsis_to_explicit_letters() -> None:
    # One broadcast axis -> a fresh shared index letter; the output ellipsis expands to the same letters
    # (ellipsis-first, as numpy orders it).
    assert expand_einsum_ellipsis("...ij->...ji", [3]) == "Aij->Aji"
    assert expand_einsum_ellipsis("...ij,...jk->...ik", [3, 3]) == "Aij,Ajk->Aik"
    # Two broadcast axes (rank-4 operand, two explicit indices).
    assert expand_einsum_ellipsis("...ij->...ji", [4]) == "ABij->ABji"


def test_expand_einsum_ellipsis_rejects_bad_forms() -> None:
    with pytest.raises(NotImplementedError):  # implicit output not supported with ellipsis
        expand_einsum_ellipsis("...ij", [3])
    with pytest.raises(NotImplementedError):  # differing ellipsis ranks (broadcast) unsupported
        expand_einsum_ellipsis("...ij,...jk->...ik", [4, 3])


@pytest.mark.parametrize(
    ("spec", "symbolic", "sizes", "backends"),
    [
        ("...ij->...ji", {"a": "(B, M, N)", "out": "(B, N, M)"}, {"B": 2, "M": 3, "N": 4}, NATIVE),
        # Ellipsis WITH a contraction: '...ij,...jk->...ik' expands to 'Aij,Ajk->Aik' (a batched GEMM).
        (
            "...ij,...jk->...ik",
            {"a": "(B, M, K)", "b": "(B, K, N)", "out": "(B, M, N)"},
            {"B": 2, "M": 3, "K": 4, "N": 5},
            ("c", "cpp"),
        ),
    ],
    ids=["batched_transpose", "batched_matmul"],
)
def test_einsum_ellipsis_batched_matmul_e2e(
    spec: str, symbolic: dict[str, str], sizes: dict[str, int], backends: tuple[str, ...]
) -> None:
    rng = np.random.default_rng(0)
    shapes = {name: tuple(sizes[dim.strip()] for dim in text.strip("()").split(",")) for name, text in symbolic.items()}
    operands = [name for name in shapes if name != "out"]
    src = (
        f"import numpy as np\ndef f({', '.join([*operands, 'out'])}):\n"
        f"    out[:] = np.einsum('{spec}', {', '.join(operands)})\n"
    )
    assert_all_ok(
        run_op(
            src,
            "f",
            {name: rng.random(shapes[name]) for name in operands},
            {"out": shapes["out"]},
            sizes,
            shapes=symbolic,
            backends=backends,
        ),
        f"einsum-ellipsis-{len(operands)}",
    )


def test_const_coerces_numpy_scalar() -> None:
    from hpcagent_bench.translators.numpyto_common.lib_nodes import const_

    ci = const_(np.int64(0))
    assert type(ci.value) is int
    assert ci.value == 0
    cf = const_(np.float64(1.5))
    assert type(cf.value) is float
    assert cf.value == 1.5
    # plain Python values pass through untouched.
    assert type(const_(3).value) is int
    assert type(const_(2.0).value) is float
