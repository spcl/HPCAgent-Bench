# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A by-value scalar declared a FLOAT in ``init.scalars`` is typed ``double`` -- never truncated to int."""

import ctypes
import json
import pathlib
import tempfile

import numpy as np

# body-assigned staged read (the `a_index = a[i]` shape a nest extractor produces): `v` is written before read, holds
# a[i] (double).
STAGED_SRC = (
    "def g(a, out, v):\n"
    "    out[0] = 0.0\n"
    "    for i in range(len(a)):\n"
    "        v = a[i]\n"
    "        if v > 0.5:\n"
    "            out[0] = out[0] + v\n"
)


def bench_info_(func: str, scalar: str) -> dict[str, object]:
    """bench_info for a kernel whose scalar argument is a float input, not a sizing symbol."""
    return {
        "benchmark": {
            "name": "k",
            "short_name": "k",
            "relative_path": "",
            "module_name": "k",
            "func_name": func,
            "parameters": {"S": {"N": 16}},
            "input_args": ["a", "out", scalar],
            "array_args": ["a", "out"],
            "output_args": ["out"],
            "init": {"arrays": {"a": "(N,)", "out": "(1,)"}, "scalars": {scalar: 0.0}},
        }
    }


def emit_(src: str, func: str, scalar: str) -> tuple[pathlib.Path, str, str, str]:
    from hpcagent_bench.translators.numpyto_c.emit import emit_c, emit_cpp
    from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel
    from hpcagent_bench.translators.numpyto_common.lowering import lower
    from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran

    d = pathlib.Path(tempfile.mkdtemp())
    (d / "k_numpy.py").write_text(src)
    (d / "bi.json").write_text(json.dumps(bench_info_(func, scalar)))
    c = emit_c(lower(parse_kernel(d / "k_numpy.py", d / "bi.json")), fn_name=func)
    cpp = emit_cpp(lower(parse_kernel(d / "k_numpy.py", d / "bi.json")), fn_name=func)
    f90 = emit_fortran(lower(parse_kernel(d / "k_numpy.py", d / "bi.json")), fn_name=func)
    return d, c, cpp, f90


def test_staged_body_assigned_scalar_declared_double_all_langs() -> None:
    d_, c, cpp, f90 = emit_(STAGED_SRC, "g", "v")
    assert "double v" in c, c
    assert "double v" in cpp, cpp
    assert "integer(c_int64_t), value :: v" not in f90, f90


def test_staged_scalar_fortran_compiles_and_runs() -> None:
    import shutil
    import subprocess

    if shutil.which("gfortran") is None:
        import pytest

        pytest.skip("no gfortran")
    d, c_, cpp_, f90 = emit_(STAGED_SRC, "g", "v")
    (d / "g.f90").write_text(f90)
    so = d / "libg.so"
    cmd = ["gfortran", "-O2", "-fPIC", "-shared", "-ffp-contract=off", str(d / "g.f90"), "-o", str(so)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr  # the intent(in) relaxation makes this compile

    rng = np.random.default_rng(0)
    a = rng.random(4096)  # in [0, 1)
    expected = float(a[a > 0.5].sum())
    out = np.zeros(1)
    # Bind by the emitted bind(C) signature order (arrays/syms/scalars per the canonical emit); v is the reassigned
    # value double, N the int64 size.
    sig = [ln for ln in f90.splitlines() if 'bind(C, name="g")' in ln]
    assert sig, f90  # subroutine is exported extern-C as `g`
    lib = ctypes.CDLL(str(so))
    fn = lib["g"]
    # Parameter order from the subroutine header (may span a continuation line).
    hdr = f90.split("subroutine g(", 1)[1].split(") bind", 1)[0].replace("&", " ").replace("\n", " ")
    names = [p.strip() for p in hdr.split(",") if p.strip()]
    argmap = {
        "a": a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        "out": out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        "v": ctypes.c_double(0.0),
        "N": ctypes.c_int64(len(a)),
    }
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_double) if n in ("a", "out") else (ctypes.c_double if n == "v" else ctypes.c_int64)
        for n in names
    ]
    fn.restype = None
    fn(*[argmap[n] for n in names])
    assert abs(out[0] - expected) < 1e-9, f"got {out[0]}, expected masked sum {expected}"
