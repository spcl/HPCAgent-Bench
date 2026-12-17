# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``np.floor``/``np.ceil`` on an int/int division must not use C's truncating ``/``."""

import ast
import json
import pathlib
import tempfile

import numpy as np

from hpcagent_bench.translators.numpyto_c.emit import CBodyEmitter, emit_c
from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from hpcagent_bench.translators.numpyto_common.lowering import lower
from tests.translators import op_oracle as oo

#: Mirrors cp2k_grid_integrate's periodic-wrap shape (see the Fortran test for the full kernel this is distilled from).
SRC = (
    "import numpy as np\n"
    "def f(a, b, out):\n"
    "    for i in range(a.shape[0]):\n"
    "        shifted = float(i) - float(int(a[i]))\n"
    "        period = float(int(b[i]))\n"
    "        for j in range(out.shape[1]):\n"
    "            out[i, j] = shifted - period * np.floor(shifted / period)\n"
)
A = np.array([5, 0, 10, 3], dtype=np.int64)
B = np.array([4, 4, 4, 4], dtype=np.int64)


def test_floor_of_forward_substituted_scalar_stays_real_division() -> None:
    status = oo.run_op(
        SRC,
        "f",
        {"a": A, "b": B},
        {"out": (4, 2)},
        {"N": 4, "K": 2},
        shapes={"a": "(N,)", "b": "(N,)", "out": "(N, K)"},
        dtypes={"a": "int64", "b": "int64"},
        backends=("c", "cpp"),
    )
    assert status == {"c": "ok", "cpp": "ok"}, status


def test_emitted_c_never_truncates_the_divide_feeding_floor() -> None:
    d = pathlib.Path(tempfile.mkdtemp())
    npy = d / "f.py"
    npy.write_text(SRC)
    bi = d / "bi.json"
    bi.write_text(
        json.dumps(
            oo.bench_info_(
                "f",
                ["a", "b"],
                ["out"],
                {"a": "(N,)", "b": "(N,)", "out": "(N, K)"},
                {"N": 4, "K": 2},
                {"a": "int64", "b": "int64"},
            )
        )
    )
    text = emit_c(lower(parse_kernel(npy, bi)), fn_name="f")
    # The int/int divide feeding floor() must route through int_floor (exact, non-truncating), never a bare C64 ``/``
    # between the two INT() casts BuiltinCastRewriter left behind.
    body = text[text.rindex("void f(") :]
    assert "int_floor(" in body, body
    assert ") / (" not in body, body


#: N, K as plain shape symbols, so the emitter's own ``kir.symbols`` (no lowering pass involved) makes
#: ``is_signed_int_operand`` -- ``emit_floordiv``/``emit_ceildiv``'s stricter, array-free pluto gate -- true for both.
SYM_SRC = (
    "import numpy as np\n"
    "def g(a, out):\n"
    "    N, K = a.shape\n"
    "    for i in range(N):\n"
    "        for j in range(K):\n"
    "            out[i, j] = a[i, j]\n"
)


def sym_kir() -> KernelIR:
    return lower(oo.parse_source(SYM_SRC, "g", ["a"], ["out"], {"a": "(N, K)", "out": "(N, K)"}, {"N": 8, "K": 4}))


def test_pluto_mode_keeps_the_ceild_spelling_for_np_ceil_of_symbols() -> None:
    emitter = CBodyEmitter(sym_kir())
    emitter.pluto = True
    div = ast.parse("N / K", mode="eval").body
    call = ast.Call(func=ast.Name(id="ceil", ctx=ast.Load()), args=[div], keywords=[])
    assert emitter.emit_expr(call) == "ceild(N, K)"
