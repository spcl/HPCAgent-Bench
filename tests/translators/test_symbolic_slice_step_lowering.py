# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""A BOUNDED slice whose step is a runtime value lowers as ``lo + pos * step``."""

import numpy as np

from hpcagent_bench.translators.numpyto_c.emit import emit_c
from hpcagent_bench.translators.numpyto_common.lowering import lower
from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran
from tests.translators import op_oracle as oo
from tests.translators.op_oracle import run_op

NATIVE = ("c", "cpp", "fortran")

#: 1..12, so a walked stride is visible in the RESULT: ``[:10:3]`` -> 1 4 7 10.
A12 = np.arange(1.0, 13.0)

#: The tap, distilled: one bounded slice whose step is an ABI argument.
SRC = "import numpy as np\ndef f(x, stride, out):\n    out[:] = x[:(4 - 1) * stride + 1:stride] * 1.0\n"

SHAPES = {"x": "(N,)", "out": "(4,)"}


def signature(text: str) -> str:
    """The emitted kernel's parameter list -- the ABI the harness calls through."""
    for line in text.splitlines():
        if line.startswith("void f(") or "subroutine f(" in line.lower():
            return line
    raise AssertionError("no kernel signature in:\n" + text)


def emit_(target: str) -> str:
    kir = lower(oo.parse_source(SRC, "f", ["x", "stride"], ["out"], SHAPES, {"N": 12}))
    return emit_c(kir, fn_name="f") if target == "c" else emit_fortran(kir, fn_name="f")


def test_the_runtime_stride_stays_an_integer_parameter() -> None:
    """Two things at once, and both are how this lowering goes wrong."""
    c_sig = signature(emit_("c"))
    assert "int64_t stride" in c_sig or "int stride" in c_sig, c_sig
    f_text = emit_("fortran")
    assert "stride" in signature(f_text), f_text
    assert "real" not in next(ln for ln in f_text.lower().splitlines() if "stride" in ln and "::" in ln), f_text


def test_symbolic_stride_matches_numpy_on_every_native_backend() -> None:
    assert run_op(SRC, "f", {"x": A12, "stride": 3}, {"out": (4,)}, {"N": 12}, shapes=SHAPES, backends=NATIVE) == {
        "c": "ok",
        "cpp": "ok",
        "fortran": "ok",
    }


def test_two_different_runtime_strides_do_not_collapse() -> None:
    """Two taps in one kernel, each with its OWN runtime stride."""
    src = (
        "import numpy as np\n"
        "def f(x, sa, sb, out_a, out_b):\n"
        "    out_a[:] = x[:(4 - 1) * sa + 1:sa] * 1.0\n"
        "    out_b[:] = x[:(4 - 1) * sb + 1:sb] * 1.0\n"
    )
    assert run_op(
        src,
        "f",
        {"x": A12, "sa": 2, "sb": 3},
        {"out_a": (4,), "out_b": (4,)},
        {"N": 12},
        shapes={"x": "(N,)", "out_a": "(4,)", "out_b": "(4,)"},
        backends=NATIVE,
    ) == {"c": "ok", "cpp": "ok", "fortran": "ok"}


def test_a_strided_assignment_target_takes_a_runtime_step() -> None:
    """The other side of the same slot: ``out[::s] = ...`` scales the DESTINATION index."""
    src = "import numpy as np\ndef f(x, stride, out):\n    out[:(4 - 1) * stride + 1:stride] = x[:4] * 1.0\n"
    assert run_op(
        src,
        "f",
        {"x": A12, "stride": 3},
        {"out": (12,)},
        {"N": 12},
        shapes={"x": "(N,)", "out": "(N,)"},
        backends=NATIVE,
    ) == {"c": "ok", "cpp": "ok", "fortran": "ok"}
