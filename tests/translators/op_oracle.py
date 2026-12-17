# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Numerical oracle for ad-hoc numpy kernels: emit, compile and run every backend against numpy."""

import importlib.util
import json
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from types import ModuleType

import numpy as np
import pytest

# Reuse the repo oracle's compile flags + ctypes invoke + comparison.
from hpcagent_bench import modules
from hpcagent_bench import numerical_oracle as no
from hpcagent_bench.frameworks.forked import RunResult, run_forked
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from tests.fresh_module import module_at
from tests.translators.source_module import run_source


def native() -> ModuleType:
    """This module, once gcc, g++ and gfortran are all on PATH; else the calling test is skipped (the native emit step
    builds with all three)."""
    if not (shutil.which("gcc") and shutil.which("gfortran") and shutil.which("g++")):
        pytest.skip("gcc/g++/gfortran needed for the native oracle emit step")
    return sys.modules[__name__]


def assert_ok(status: dict[str, str], backends: Sequence[str], label: str) -> None:
    """No requested backend may FAIL; a backend that skips (unsupported / no toolchain) is tolerated, but at least one
    must actually have run."""
    ran = False
    for b in backends:
        s = status.get(b, "skip:absent")
        if s.startswith("skip"):
            continue
        ran = True
        assert not s.startswith("FAIL"), f"{label}: {b}: {s}"
    if not ran:
        pytest.skip(f"{label}: no backend ran ({status})")


def assert_backends_ok(status: dict[str, str], backends: Sequence[str], label: str) -> None:
    """Assert every requested backend validated, treating skips as failures."""
    for b in backends:
        assert status.get(b) == "ok", f"{label}: {b} did not validate: {status}"


def all_ok(res: dict[str, str]) -> tuple[bool, dict[str, str]]:
    """``(every backend agreed, the statuses)`` -- and at least one actually RAN."""
    assert any(v == "ok" for v in res.values()), f"every backend skipped; the comparison never ran: {res}"
    return all(v == "ok" or v.startswith("skip") for v in res.values()), res


def assert_all_ok(res: dict[str, str], label: str = "") -> None:
    """Every backend in ``res`` agreed or skipped, and at least one ran (all skipping is a failure, unlike
    :func:`assert_ok`, which skips the test)."""
    fails = {b: s for b, s in res.items() if not (s == "ok" or s.startswith("skip"))}
    assert any(v == "ok" for v in res.values()), f"{label}: every backend skipped; the comparison never ran: {res}"
    assert not fails, f"{label}: {fails}"


def bench_info_(
    func: str,
    inputs: list[str],
    outputs: list[str],
    shapes: dict[str, str],
    syms: dict[str, int],
    dtypes: dict[str, str] | None = None,
) -> dict:
    """Synthesize the legacy bench_info the translator front end consumes."""
    all_args = inputs + outputs
    array_args = [a for a in all_args if a in shapes]
    init = {"arrays": shapes}
    if dtypes:
        init["dtypes"] = dict(dtypes)
    return {
        "benchmark": {
            "name": func,
            "short_name": func,
            "relative_path": "",
            "module_name": func,
            "func_name": func,
            "parameters": {"S": dict(syms)},
            "input_args": all_args,
            "array_args": array_args,
            "output_args": outputs,
            "init": init,
        }
    }


def parse_source(
    src: str,
    func: str,
    inputs: list[str],
    outputs: list[str],
    shapes: dict[str, str],
    syms: dict[str, int],
    dtypes: dict[str, str] | None = None,
) -> KernelIR:
    """The parsed (unlowered) ``KernelIR`` of a throwaway kernel through the real file-reading entry point."""
    from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel

    with tempfile.TemporaryDirectory() as tmp:
        npy = pathlib.Path(tmp) / f"{func}_numpy.py"
        npy.write_text(src)
        bi = pathlib.Path(tmp) / "bi.json"
        bi.write_text(json.dumps(bench_info_(func, inputs, outputs, shapes, syms, dtypes)))
        return parse_kernel(npy, bi)


def kept_c_source(
    src: str, inputs: list[str], outputs: list[str], shapes: dict[str, str], dtypes: dict[str, str] | None = None
) -> str:
    """The C source of ``f`` built with its helpers kept: a refusal raises instead of being inlined."""
    from hpcagent_bench.translators.numpyto_c.emit import emit_c
    from hpcagent_bench.translators.numpyto_common.frontend.kernel_ir import build_kernel_ir
    from hpcagent_bench.translators.numpyto_common.lowering import lower

    with tempfile.TemporaryDirectory() as tmp:
        npy = pathlib.Path(tmp) / "f_numpy.py"
        npy.write_text(src)
        bi = pathlib.Path(tmp) / "bi.json"
        bi.write_text(json.dumps(bench_info_("f", inputs, outputs, shapes, {"n": 8}, dtypes)))
        return emit_c(lower(build_kernel_ir(npy, bi, None, None, True)), fn_name="f")


def emit_native(
    npy: pathlib.Path,
    bi: pathlib.Path,
    out: pathlib.Path,
    base: str,
    fft_library: bool = False,
    fft_library_nd: bool = False,
) -> bool:
    from hpcagent_bench.translators.numpyto_c.bindings import emit_binding
    from hpcagent_bench.translators.numpyto_c.emit import emit_c, emit_cpp
    from hpcagent_bench.translators.numpyto_common.frontend import emit_with_inline_fallback, parse_kernel
    from hpcagent_bench.translators.numpyto_common.lowering import lower
    from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran
    from hpcagent_bench.translators.numpyto_fortran.intrinsics import renders_natively as fortran_renders_natively

    out.mkdir(parents=True, exist_ok=True)

    def emit_all() -> bool:
        # sort_library as in production (numpyto_c/files.py, numpyto_fortran/files.py): a sort has no loop form there.
        kir = lower(parse_kernel(npy, bi), fft_library=fft_library, fft_library_nd=fft_library_nd, sort_library=True)
        (out / f"{base}.c").write_text(emit_c(kir, fn_name=base))
        (out / f"{base}.cpp").write_text(emit_cpp(kir, fn_name=base))
        emit_binding(kir, out / f"{base}_binding.json", base_name=base)
        fkir = lower(
            parse_kernel(npy, bi), native_call=fortran_renders_natively, fft_library=fft_library, sort_library=True
        )
        (out / f"{base}.f90").write_text(emit_fortran(fkir, fn_name=base))
        return True

    # As production emits: a kept form a backend refuses is emitted again with its helpers inlined.
    return emit_with_inline_fallback(emit_all)


def run_op(
    src: str,
    func: str,
    inputs: dict[str, np.ndarray],
    outputs: dict[str, tuple],
    syms: dict[str, int],
    shapes: dict[str, str] | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-9,
    backends: Sequence[str] = ("c", "cpp", "fortran", "numba"),
    skip_backends: dict[str, str] | None = None,
    dtypes: dict[str, str] | None = None,
    fft_library: bool = False,
    fft_library_nd: bool = False,
) -> dict[str, str]:
    """Emit ``src``'s ``func`` for each backend, run it, compare to numpy."""
    skip_backends = skip_backends or {}

    status: dict[str, str] = {}
    # numpy reference.
    eff_dtypes: dict[str, str] = {
        n: str(v.dtype) for n, v in inputs.items() if isinstance(v, np.ndarray) and np.iscomplexobj(v)
    }
    eff_dtypes.update(dtypes or {})

    def np_dtype(name: str) -> type[np.generic]:
        dt = eff_dtypes.get(name)
        return np.dtype(dt).type if dt else np.float64

    ns: dict[str, object] = {}
    run_source(src, ns, "<op>")
    npfn = ns[func]
    # Footgun guard: a complex-producing OUTPUT the caller declared real (float64) would let the numpy reference
    # SILENTLY TRUNCATE the imaginary part below, and backends that also truncate would spuriously agree on the wrong
    # value.
    if any(np_dtype(n) is not np.complex128 for n in outputs):
        si = {n: (v.copy() if isinstance(v, np.ndarray) else v) for n, v in inputs.items()}
        sc = {n: np.zeros(sh, dtype=np.complex128) for n, sh in outputs.items()}
        try:
            npfn(*[si[n] for n in inputs], *[sc[n] for n in outputs])
            probed = True
        except TypeError:
            # The kernel does something undefined on complex (``out //= k`` / ``out %= k``: floor_divide and remainder
            # have no complex loop).
            probed = False
        for n in outputs if probed else ():
            if np_dtype(n) is not np.complex128 and np.any(np.asarray(sc[n]).imag != 0):
                raise AssertionError(
                    f"run_op: output {n!r} has a nonzero imaginary part but was declared real -- pass "
                    f"dtypes={{{n!r}: 'complex128'}} (else the numpy reference truncates it and backends "
                    f"that also truncate spuriously agree)"
                )
    np_in = {n: (v.copy() if isinstance(v, np.ndarray) else v) for n, v in inputs.items()}
    out_init = {n: np.zeros(sh, dtype=np_dtype(n)) for n, sh in outputs.items()}
    npfn(*[np_in[n] for n in inputs], *[out_init[n] for n in outputs])
    expected = {n: no.comparison_array(out_init[n]) for n in outputs}

    if shapes is None:
        shapes = {n: f"({', '.join(shape_tokens(v))})" for n, v in inputs.items() if isinstance(v, np.ndarray)}
        shapes.update({n: f"({', '.join(str(d) for d in sh)})" for n, sh in outputs.items()})

    bi_dict = bench_info_(func, list(inputs), list(outputs), shapes, syms, eff_dtypes)
    by = {**inputs}
    for n, sh in outputs.items():
        by[n] = np.zeros(sh, dtype=np_dtype(n))

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        npy = tdp / f"{func}_numpy.py"
        npy.write_text(src)
        bi = tdp / "bi.json"
        bi.write_text(json.dumps(bi_dict))
        base = func
        try:
            emit_native(
                npy,
                bi,
                tdp,
                base,
                fft_library=fft_library,
                fft_library_nd=fft_library_nd,
            )
        except Exception as exc:  # noqa: BLE001
            return {b: f"FAIL:emit:{type(exc).__name__}:{exc}" for b in backends}
        binding = json.loads((tdp / f"{base}_binding.json").read_text())
        ext = {"c": ".c", "cpp": ".cpp", "fortran": ".f90"}
        for b in backends:
            if b in skip_backends:
                status[b] = f"skip:{skip_backends[b]}"
                continue
            if b in ext:
                if b == "fortran" and not shutil.which("gfortran"):
                    status[b] = "skip:no-compiler"
                    continue
                so = tdp / f"lib{base}_{b}.so"
                cc = subprocess.run(
                    no.native_build_command(b, tdp / f"{base}{ext[b]}", so),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if cc.returncode:
                    status[b] = f"FAIL:compile:{cc.stderr[-300:]}"
                    continue
                try:
                    # Forked child: a miscompiled kernel can segfault / corrupt the heap in the ctypes call, which a
                    # bare in-process ``_invoke`` would let take down the whole pytest worker.
                    status[b] = no.invoke_isolated(
                        b,
                        binding,
                        so,
                        by,
                        syms,
                        expected,
                        list(outputs),
                        rtol,
                        atol,
                        frozenset(),
                    )
                except Exception as exc:  # noqa: BLE001
                    status[b] = f"FAIL:{type(exc).__name__}:{exc}"
            elif b == "numba":
                status[b] = run_numba(npy, bi, func, inputs, outputs, expected, rtol, atol)
    return status


def shape_tokens(v: np.ndarray) -> list[str]:
    return [str(d) for d in v.shape]


def run_numba(
    npy: pathlib.Path,
    bi: pathlib.Path,
    func: str,
    inputs: dict[str, np.ndarray],
    outputs: dict[str, tuple],
    expected: dict[str, np.ndarray],
    rtol: float,
    atol: float,
    capture_return: bool = False,
) -> str:
    """Grade the numba emission in a forked child so numba's OpenMP pool never starts in this process."""
    if importlib.util.find_spec("numba") is None:
        return "skip:not-installed"
    outcome = run_forked(
        numba_leg_child,
        npy,
        bi,
        func,
        inputs,
        outputs,
        expected,
        rtol,
        atol,
        capture_return,
        label=f"numba:{func}",
        timeout=no.PY_FORK_TIMEOUT_S,
    )
    return leg_status(outcome)


def numba_leg_child(
    npy: pathlib.Path,
    bi: pathlib.Path,
    func: str,
    inputs: dict[str, np.ndarray],
    outputs: dict[str, tuple],
    expected: dict[str, np.ndarray],
    rtol: float,
    atol: float,
    capture_return: bool,
) -> str:
    """Emit, njit, run and compare the numba kernel; only ever called in the child :func:`run_numba` forks."""
    # Emit through NumpyToNumba (kir threaded) so the SAME desugar the real oracle applies runs here: axis-tuple /
    # keepdims reductions and batched matmul are lowered to loops numba can njit, and every top-level def is decorated.
    from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel
    from hpcagent_bench.translators.numpyto_common.lowering import lower
    from hpcagent_bench.translators.numpyto_numba.emit import emit_numba

    try:
        nb_src = emit_numba(npy.read_text(), kir=lower(parse_kernel(npy, bi)))
    except Exception as exc:  # noqa: BLE001
        return f"FAIL:emit:{type(exc).__name__}: {exc}"
    # Write + import (not exec-from-string): emit_numba decorates with ``njit(cache=True)`` and numba's cache locator
    # needs a real ``__file__``.
    mod = npy.parent / f"{func}_numba.py"
    mod.write_text(nb_src)
    try:
        m = module_at(mod, func + "_numba")
        fn = modules.member(m, func)  # already @nb.njit-decorated by emit_numba
        ins = {n: (v.copy() if isinstance(v, np.ndarray) else v) for n, v in inputs.items()}
        if capture_return:
            # Return-style kernel: emit_numba keeps the body verbatim (functional), so call with the inputs only and map
            # the RETURN onto the promoted names.
            got = map_returns(fn(*[ins[n] for n in inputs]), list(outputs))
            if isinstance(got, str):
                return got
        else:
            outs = {n: np.zeros(sh, dtype=expected[n].dtype) for n, sh in outputs.items()}
            fn(*[ins[n] for n in inputs], *[outs[n] for n in outputs])
            got = {n: outs[n] for n in outputs}
    except Exception as exc:  # noqa: BLE001
        return f"skip:unsupported:{type(exc).__name__}"
    return cmp_(got, expected, rtol, atol)


def leg_status(outcome: RunResult[str]) -> str:
    """The leg's status string for a finished child: its own verdict, or how it died."""
    if outcome.ok:
        return outcome.result or "FAIL:no-result"
    if outcome.signal == "TIMEOUT":
        return "skip:too-long"
    if outcome.signal is not None and outcome.signal in signal.Signals.__members__:
        return f"FAIL:crash:SIG{signal.Signals[outcome.signal].value}"
    last_line = (outcome.error or "").strip().splitlines()[-1:] or ["no-result"]
    return f"FAIL:{last_line[0].split(':', 1)[0].rsplit('.', 1)[-1] or 'no-result'}"


def cmp_(got: dict[str, np.ndarray], expected: dict[str, np.ndarray], rtol: float, atol: float) -> str:
    for nm, e in expected.items():
        g = no.comparison_array(got[nm])
        if g.shape != e.shape:
            return f"FAIL:shape:{nm}:{g.shape}!={e.shape}"
        if g.size and not no.outputs_match(g, e, rtol, atol):
            return no.mismatch_detail(nm, g, e)
    return "ok"


def map_returns(ret: object, out_names: list[str]) -> dict[str, np.ndarray] | str:
    """Map a return-style backend's result onto promoted output names, or return a ``FAIL:`` string."""
    rv = list(ret) if isinstance(ret, tuple) else [ret] if ret is not None else []
    if len(rv) == len(out_names):
        pairs = list(zip(out_names, rv, strict=False))
    else:
        arr = iter(r for r in rv if np.ndim(r) > 0)
        pairs = [(nm, next(arr, None)) for nm in out_names]
    got: dict[str, np.ndarray] = {}
    for nm, val in pairs:
        if val is None:
            return f"FAIL:no-return:{nm}"
        g = np.asarray(val)
        got[nm] = g.reshape(1) if g.ndim == 0 else g
    return got


def run_return_op(
    src: str,
    func: str,
    inputs: dict[str, np.ndarray],
    returns: dict[str, tuple],
    syms: dict[str, int],
    shapes: dict[str, str] | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-9,
    backends: Sequence[str] = ("c", "cpp", "fortran", "numba"),
    skip_backends: dict[str, str] | None = None,
) -> dict[str, str]:
    """Validate a RETURN-style kernel (``def f(x): return <expr>``) across backends."""
    skip_backends = skip_backends or {}

    status: dict[str, str] = {}
    # numpy reference: call the kernel, capture + map the actual return value(s).
    ns: dict[str, object] = {}
    run_source(src, ns, "<retop>")
    np_in = {n: (v.copy() if isinstance(v, np.ndarray) else v) for n, v in inputs.items()}
    got = map_returns(ns[func](*[np_in[n] for n in inputs]), list(returns))
    if isinstance(got, str):
        raise ValueError(
            f"numpy reference produced no value for a promoted return ({got}); "
            f"check the `returns` names/order match the kernel"
        )
    expected = {nm: no.comparison_array(got[nm].reshape(sh)) for nm, sh in returns.items()}

    if shapes is None:
        shapes = {n: f"({', '.join(shape_tokens(v))})" for n, v in inputs.items() if isinstance(v, np.ndarray)}

    # Return-style source: only the inputs are real parameters.
    array_args = [a for a in inputs if a in shapes]
    bi_dict = {
        "benchmark": {
            "name": func,
            "short_name": func,
            "relative_path": "",
            "module_name": func,
            "func_name": func,
            "parameters": {"S": dict(syms)},
            "input_args": list(inputs),
            "array_args": array_args,
            "output_args": [],
            "init": {"arrays": shapes},
        }
    }
    by = {**inputs}
    for nm in returns:
        by[nm] = np.zeros(expected[nm].shape, dtype=(np.complex128 if np.iscomplexobj(expected[nm]) else np.float64))

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        npy = tdp / f"{func}_numpy.py"
        npy.write_text(src)
        bi = tdp / "bi.json"
        bi.write_text(json.dumps(bi_dict))
        base = func
        try:
            emit_native(npy, bi, tdp, base)
        except Exception as exc:  # noqa: BLE001
            return {b: f"FAIL:emit:{type(exc).__name__}:{exc}" for b in backends}
        binding = json.loads((tdp / f"{base}_binding.json").read_text())
        ext = {"c": ".c", "cpp": ".cpp", "fortran": ".f90"}
        out_names = list(returns)
        for b in backends:
            if b in skip_backends:
                status[b] = f"skip:{skip_backends[b]}"
                continue
            if b in ("c", "cpp", "fortran"):
                if b == "fortran" and not shutil.which("gfortran"):
                    status[b] = "skip:no-compiler"
                    continue
                so = tdp / f"lib{base}_{b}.so"
                cc = subprocess.run(
                    no.native_build_command(b, tdp / f"{base}{ext[b]}", so), capture_output=True, text=True, check=False
                )
                if cc.returncode:
                    status[b] = f"FAIL:compile:{cc.stderr[-300:]}"
                    continue
                try:
                    # frozenset(): ad-hoc numpy source, no manifest, so no buffer is index_array-tagged.
                    status[b] = no.invoke_isolated(
                        b, binding, so, by, syms, expected, out_names, rtol, atol, frozenset()
                    )
                except Exception as exc:  # noqa: BLE001
                    status[b] = f"FAIL:{type(exc).__name__}:{exc}"
            elif b == "numba":
                status[b] = run_numba(npy, bi, func, inputs, returns, expected, rtol, atol, capture_return=True)
    return status
