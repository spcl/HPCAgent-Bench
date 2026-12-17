# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``np.reshape`` renders as Fortran's ``RESHAPE`` intrinsic instead of a copy loop nest."""

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_common.lowering import lower
from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran
from hpcagent_bench.translators.numpyto_fortran.intrinsics import renders_natively
from tests.translators.op_oracle import parse_source, run_op

RNG = np.random.default_rng(0)

#: The shape every case below reshapes FROM, and the sizes its symbols take.
SRC_SHAPE = "(NA, NB, NC)"
SRC_DIMS = (3, 4, 5)
SYMS = {"NA": 3, "NB": 4, "NC": 5, "NP": 60}


def emit(body: str, out_shape: str) -> str:
    """``body`` through the path ``numpyto --target fortran`` takes."""
    kir = parse_source(body, "rs", ["a"], ["out"], {"a": SRC_SHAPE, "out": out_shape}, SYMS)
    return emit_fortran(lower(kir, native_call=renders_natively), fn_name="rs")


def kernel(newshape: str) -> str:
    return f"import numpy as np\ndef rs(a, out):\n    out[:] = np.reshape(a, {newshape})\n"


def check(res: dict[str, str]) -> None:
    # Both asserted: ``all()`` over an empty dict is vacuously true, so a harness that ran nothing would read as a pass.
    assert set(res) == {"fortran"}, res
    assert all(v == "ok" for v in res.values()), res


#: numpy ``(NA * NB, NC)`` -- the flatten-leading-axes reshape every im2col convolution performs.
FLATTEN = "(a.shape[0] * a.shape[1], a.shape[2])"


def test_the_intrinsic_replaces_the_copy_nest_and_reverses_the_dims() -> None:
    src = emit(kernel(FLATTEN), "(NA * NB, NC)")
    assert "_rs0" not in src, src
    line = next(line for line in src.splitlines() if "RESHAPE(" in line)
    assert line.index("NC") < line.index("NA * NB"), line


@pytest.mark.parametrize(
    ("newshape", "out_shape", "sym_shape"),
    [
        (FLATTEN, (12, 5), "(NA * NB, NC)"),
        ("(a.shape[0], a.shape[1] * a.shape[2])", (3, 20), "(NA, NB * NC)"),
        ("(a.shape[0] * a.shape[1] * a.shape[2],)", (60,), "(NA * NB * NC,)"),
        ("(a.shape[1], a.shape[0], a.shape[2])", (4, 3, 5), "(NB, NA, NC)"),
    ],
)
def test_reshape_matches_numpy(newshape: str, out_shape: tuple[int, ...], sym_shape: str) -> None:
    body = kernel(newshape)
    assert "RESHAPE(" in emit(body, sym_shape)
    res = run_op(
        body,
        "rs",
        {"a": RNG.standard_normal(SRC_DIMS)},
        {"out": out_shape},
        dict(SYMS),
        shapes={"a": SRC_SHAPE, "out": sym_shape},
        backends=("fortran",),
    )
    check(res)


@pytest.mark.parametrize(
    ("newshape", "out_shape"),
    [
        # ``order="F"`` ravels along the axis order the emitter has already reversed, which is not what ``RESHAPE`` does
        # -- the nest is the only correct rendering.
        (f"{FLATTEN}, order='F'", "(NA * NB, NC)"),
        # numpy's ``-1`` means "infer this axis"; Fortran has no spelling for it.
        ("(-1, a.shape[2])", "(NA * NB, NC)"),
        # ``RESHAPE`` REQUIRES source and result to hold the same element count while the nest merely indexes, so two
        # extents that agree in every preset but are not provably equal keep the nest rather than fail to build.
        ("(out.shape[0],)", "(NP,)"),
    ],
    ids=["fortran_order", "inferred_extent", "unprovable_element_count"],
)
def test_reshape_the_intrinsic_cannot_express_keeps_the_nest(newshape: str, out_shape: str) -> None:
    assert "RESHAPE(" not in emit(kernel(newshape), out_shape)
