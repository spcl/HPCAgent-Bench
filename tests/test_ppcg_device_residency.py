# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ppcg_hip`` follows the GPU residency contract (docs/abi_contract.md Sec. 10): the host-code rewrite drops
ppcg's per-array device mirrors (checked on ppcg-shaped strings), and the .so receives cupy device pointers
(duck-typed, then end to end where cupy and hipcc exist)."""

import ctypes
import pathlib
import shutil
import subprocess
import textwrap
from collections.abc import Callable

import numpy as np
import pytest

from hpcagent_bench.categories import Language
from hpcagent_bench.columns import FRAMEWORKS
from hpcagent_bench.frameworks import native_runtime, pluto_framework
from hpcagent_bench.frameworks.errors import NotSupportedByFramework
from hpcagent_bench.polyhedral import ppcg as ppcg_transform
from hpcagent_bench.polyhedral.ppcg import device_resident_host

# fixture

#: A hand-written stand-in for what hipify-perl produces from ppcg's ``--target=cuda`` output on a
#: trivial ``axpy``-shaped kernel: two array arguments (one in, one in/out) and a scalar. This is
#: the SHAPE ppcg always emits (mirror declare / malloc / H2D / launch / D2H / free), not a capture
#: of a real run -- ppcg is not installed here (see the module docstring).
PPCG_HIPIFIED_HOST = textwrap.dedent("""\
    #include <hip/hip_runtime.h>
    #include "kernel_kernel.hu"

    void kernel(float alpha, float *A, float *B, int n)
    {
      float *dev_A;
      float *dev_B;

      hipMalloc((void **) &dev_A, (n) * sizeof(float));
      hipMalloc((void **) &dev_B, (n) * sizeof(float));
      hipMemcpy(dev_A, A, (n) * sizeof(float), hipMemcpyHostToDevice);
      hipMemcpy(dev_B, B, (n) * sizeof(float), hipMemcpyHostToDevice);
      {
        dim3 k0_dimBlock(256);
        dim3 k0_dimGrid((n + 255) / 256);
        kernel0<<<k0_dimGrid, k0_dimBlock>>>(alpha, dev_A, dev_B, n);
      }
      hipMemcpy(B, dev_B, (n) * sizeof(float), hipMemcpyDeviceToHost);
      hipFree(dev_A);
      hipFree(dev_B);
    }
    """)


def test_device_resident_host_aliases_the_mirror_and_keeps_the_launch() -> None:
    rewritten = device_resident_host(PPCG_HIPIFIED_HOST, "kernel")
    for gone in ("hipMalloc", "hipMemcpy", "hipFree"):
        assert gone not in rewritten, f"{gone!r} survived the rewrite:\n{rewritten}"
    # Each mirror IS the caller's pointer: the .so's entry uses what the harness handed it
    # instead of a copy it made itself, and the launch that reads the mirror is untouched.
    assert "float *dev_A = (float *) A;" in rewritten, rewritten
    assert "float *dev_B = (float *) B;" in rewritten, rewritten
    assert "kernel0<<<k0_dimGrid, k0_dimBlock>>>(alpha, dev_A, dev_B, n);" in rewritten, rewritten
    # The signature itself is untouched: A/B are still device pointers by the CALLER's contract
    # (cp_copy_func stages them before the call), not by anything this rewrite adds to the type.
    assert "void kernel(float alpha, float *A, float *B, int n)" in rewritten, rewritten


#: ppcg's real host output (``mm_fp64``, hipified): every mirror call sits inside ppcg's own
#: ``cudaCheckReturn`` macro.
PPCG_CHECKED_HOST = textwrap.dedent("""\
    void kernel(double *A, double *B, double *C, int N)
    {
        double *dev_A;
        double *dev_C;

        cudaCheckReturn(hipMalloc((void **) &dev_A, (N) * (N) * sizeof(double)));
        cudaCheckReturn(hipMalloc((void **) &dev_C, (N) * (N) * sizeof(double)));
        cudaCheckReturn(hipMemcpy(dev_A, A, (N) * (N) * sizeof(double), hipMemcpyHostToDevice));
        cudaCheckReturn(hipMemcpy(dev_C, C, (N) * (N) * sizeof(double), hipMemcpyHostToDevice));
        kernel0 <<<k0_dimGrid, k0_dimBlock>>> (dev_A, B, dev_C, N);
        cudaCheckKernel();
        cudaCheckReturn(hipMemcpy(C, dev_C, (N) * (N) * sizeof(double), hipMemcpyDeviceToHost));
        cudaCheckReturn(hipFree(dev_A));
        cudaCheckReturn(hipFree(dev_C));
    }
    """)


def test_a_device_resident_entry_waits_for_its_kernels_before_it_returns() -> None:
    """The dropped device-to-host copy was the entry's only wait: without the synchronize, fdtd_2d returned while its
    kernels ran, the caller read stale outputs and freed buffers under them (hipErrorIllegalAddress)."""
    rewritten = device_resident_host(PPCG_CHECKED_HOST, "kernel")
    body = rewritten.rstrip()
    assert body.endswith(ppcg_transform.DEVICE_SYNC + "}"), rewritten
    assert rewritten.count("hipDeviceSynchronize") == 1, rewritten


def test_device_resident_host_strips_mirror_calls_inside_ppcgs_check_macro() -> None:
    """Left in place, ``hipMalloc(&dev_A)`` overwrites the alias with a fresh buffer: the kernel
    reads garbage and writes into memory that is then freed."""
    rewritten = device_resident_host(PPCG_CHECKED_HOST, "kernel")
    for gone in ("hipMalloc", "hipMemcpy", "hipFree"):
        assert gone not in rewritten, f"{gone!r} survived the rewrite:\n{rewritten}"
    assert "kernel0 <<<k0_dimGrid, k0_dimBlock>>> (dev_A, B, dev_C, N);" in rewritten, rewritten
    assert "cudaCheckKernel();" in rewritten, rewritten


#: ppcg 0.09.3's real host output for a rank-2 VLA parameter plus a translator-LOCAL transient,
#: hipified and trimmed to the entry (``tsvc_2_s235`` + ``fuse_stencil_through_transient`` shapes):
#: a brace-less ``if`` guarding a copy, a mirror of a VLA parameter whose type is ``T (*)[N]``, and a
#: mirror of a host ``malloc`` the translator made inside the entry.
PPCG_VLA_TRANSIENT_HOST = textwrap.dedent("""\
    extern "C" void s_fp64(int64_t N, double *restrict a, double aa[restrict N][N]) {
            double *tmp = (double *)malloc((size_t)((N)) * sizeof(double));
            if (N >= 1) {
              double *dev_a;
              double *dev_aa;
              double *dev_tmp;

              cudaCheckReturn(hipMalloc((void **) &dev_a, (N) * sizeof(double)));
              cudaCheckReturn(hipMalloc((void **) &dev_aa, (N) * (N) * sizeof(double)));
              cudaCheckReturn(hipMalloc((void **) &dev_tmp, (N) * sizeof(double)));

              if (N >= 2)
                cudaCheckReturn(hipMemcpy(dev_aa, aa, (N) * (N) * sizeof(double), hipMemcpyHostToDevice));
              {
                kernel0 <<<k0_dimGrid, k0_dimBlock>>> (dev_a, dev_aa, dev_tmp, N);
                cudaCheckKernel();
              }

              if (N >= 2)
                cudaCheckReturn(hipMemcpy(aa, dev_aa, (N) * (N) * sizeof(double), hipMemcpyDeviceToHost));
              cudaCheckReturn(hipMemcpy(tmp, dev_tmp, (N) * sizeof(double), hipMemcpyDeviceToHost));
              cudaCheckReturn(hipFree(dev_a));
              cudaCheckReturn(hipFree(dev_aa));
              cudaCheckReturn(hipFree(dev_tmp));
            }
            free(tmp);
    }
    """)


def test_device_resident_host_casts_a_vla_parameter_to_the_kernels_flat_pointer() -> None:
    """Renaming ``dev_aa`` to ``aa`` handed ``double (*)[N]`` to the kernel's ``double *``, which
    hipcc refuses ("cannot initialize a parameter of type 'double *'"): every rank>=2 kernel failed
    to build. The alias casts once, at the declaration, to the flat view ppcg's mirror had."""
    rewritten = device_resident_host(PPCG_VLA_TRANSIENT_HOST, "s_fp64")
    assert "double *dev_aa = (double *) aa;" in rewritten, rewritten
    assert "double *dev_a = (double *) a;" in rewritten, rewritten
    assert "kernel0 <<<k0_dimGrid, k0_dimBlock>>> (dev_a, dev_aa, dev_tmp, N);" in rewritten, rewritten
    assert "&dev_a," not in rewritten, rewritten
    assert "&dev_aa," not in rewritten, rewritten
    assert "hipMemcpy(dev_aa" not in rewritten, rewritten
    assert "hipMemcpy(aa" not in rewritten, rewritten


def test_device_resident_host_keeps_the_mirror_of_a_local_host_transient() -> None:
    """``tmp`` is a host ``malloc`` inside the entry, not a staged argument: aliasing it handed the
    kernel a HOST pointer and the run crashed. Its mirror keeps ppcg's own malloc/copy/free."""
    rewritten = device_resident_host(PPCG_VLA_TRANSIENT_HOST, "s_fp64")
    assert "double *dev_tmp;" in rewritten, rewritten
    for kept in ("hipMalloc((void **) &dev_tmp,", "hipMemcpy(tmp, dev_tmp,", "hipFree(dev_tmp)"):
        assert kept in rewritten, f"{kept!r} was stripped:\n{rewritten}"
    assert "(double *) tmp" not in rewritten, rewritten


def test_device_resident_host_leaves_a_braceless_if_a_statement_to_guard() -> None:
    """ppcg guards a copy with a brace-less ``if (N >= 2)``. Deleting the copy line made the NEXT
    statement the guarded one (the kernel launch block ran only when ``N >= 2``) or, before a ``}``,
    broke the build ("expected statement"). The copy becomes an empty statement instead."""
    rewritten = device_resident_host(PPCG_VLA_TRANSIENT_HOST, "s_fp64")
    lines = rewritten.splitlines()
    guards = [i for i, line in enumerate(lines) if line.strip() == "if (N >= 2)"]
    assert len(guards) == 2, rewritten
    for i in guards:
        assert lines[i + 1].strip() == ";", rewritten


@pytest.mark.parametrize(
    ("make_source", "match"),
    [
        # A ppcg host that does not match the mirror shape (e.g. already hand-edited, or a future ppcg version with
        # a different codegen) must fail LOUD, not silently emit ppcg's own text back out as if it had been made
        # device-resident.
        (lambda: "void kernel(float *A) { A[0] = 1.0f; }\n", "dev_"),
        # A mirror that belongs to no parameter is not the shape this rewrite exists for.
        (lambda: "void kernel(int n) {\n  double *t = 0;\n  double *dev_t;\n  hipFree(dev_t);\n}\n", "dev_"),
        # Re-running the rewrite on already-rewritten code must decline (there is nothing left to strip) rather
        # than aliasing an alias.
        (lambda: device_resident_host(PPCG_HIPIFIED_HOST, "kernel"), None),
    ],
    ids=["no_mirror_to_strip", "only_a_local_is_mirrored", "idempotent_on_its_own_output"],
)
def test_device_resident_host_declines_a_source_with_no_mirror_to_strip(
    make_source: Callable[[], str], match: str | None
) -> None:
    with pytest.raises(ValueError, match=match):
        device_resident_host(make_source(), "kernel")


MM_HOST = 'f(1);\nextern "C" void mm_fp64(int64_t N, double (*restrict A)[N], double (*restrict C)[N]) {\n}\n'


@pytest.mark.parametrize(
    ("host", "name", "expected"),
    [
        (PPCG_VLA_TRANSIENT_HOST, "s_fp64", ["N", "a", "aa"]),
        (PPCG_VLA_TRANSIENT_HOST, "other", []),
        # The emitted scop passes a rank-2 array as a pointer to a VLA row; its ``(*restrict A)`` closes a
        # parenthesis inside the list, which must not end it -- else no mirror is found and the ppcg_hip column
        # refuses every rank-2 kernel.
        (MM_HOST, "mm_fp64", ["N", "A", "C"]),
    ],
    ids=["vla_and_restrict", "unknown_entry", "pointer_to_row_past_its_own_parenthesis"],
)
def test_entry_params_reads_pointer_to_row_parameters_past_their_own_parenthesis(
    host: str, name: str, expected: list[str]
) -> None:
    assert ppcg_transform.entry_params(host, name) == expected


def test_a_passthrough_is_published_and_declined_not_crashed_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ppcg copies a scop it cannot parallelize (a reduction, a carried scalar) through unchanged,
    with no ``__global__`` and so no ``dev_`` mirror. The device-residency rewrite ran on it anyway
    and raised, so 20 of llr-focus40's kernels were recorded as a RUNTIME ERROR instead of the
    decline the offload gate gives them."""
    stem = "red_fp64_pluto_input"
    cpp_backend = tmp_path / "cpp_backend"
    cpp_backend.mkdir()
    scop = cpp_backend / f"{stem}.c"
    scop.write_text(
        "void red_fp64(int64_t N, double *restrict a, double *restrict s) {\n#pragma scop\n#pragma endscop\n}\n"
    )
    fake_ppcg = tmp_path / "ppcg"
    fake_ppcg.write_text(
        "#!/bin/sh\n"
        f'cp "$(basename "$4")" {stem}_host.cu\n'
        f"printf '#include \"{stem}_kernel.hu\"\\n' > {stem}_kernel.cu\n"
        f"printf '#include \"cuda.h\"\\n' > {stem}_kernel.hu\n"
    )
    fake_hipify = tmp_path / "hipify-perl"
    fake_hipify.write_text('#!/bin/sh\n[ "$1" = -inplace ] && exit 0\ncat "$1"\n')
    for exe in (fake_ppcg, fake_hipify):
        exe.chmod(0o755)
    monkeypatch.setattr(ppcg_transform, "ppcg_lookup", lambda: (str(fake_ppcg), ""))
    monkeypatch.setattr(ppcg_transform, "hipify_exe", lambda: str(fake_hipify))
    monkeypatch.setattr(ppcg_transform, "assert_affine", lambda *a, **k: None)
    monkeypatch.setattr(ppcg_transform, "scop_inputs", lambda *a, **k: [scop])

    proc = ppcg_transform.run_ppcg(scop, Language.HIP)[1]
    assert proc.returncode == 0, proc.stderr
    assert all(p.is_file() for p in ppcg_transform.transformed_paths(scop, Language.HIP))
    with pytest.raises(NotSupportedByFramework, match="offloaded nothing"):
        ppcg_transform.transformed_sources(cpp_backend, "red", Language.HIP)


# ctypes device pointers


class FakeCupyArray:
    """Stands in for ``cupy.ndarray``: a type of the ``cupy`` package (what ``is_device_array`` reads) with
    the ``dtype`` and ``.data.ptr`` integer address ``to_ctypes`` reads -- backed by a real numpy buffer
    so the "device" pointer is dereferenceable and the round trip through ctypes is checkable."""

    __module__ = "cupy._core.core"

    def __init__(self, host: np.ndarray) -> None:
        self._host = host
        self.dtype = host.dtype

    class _Data:
        def __init__(self, ptr: int) -> None:
            self.ptr = ptr

    @property
    def data(self) -> "FakeCupyArray._Data":
        return FakeCupyArray._Data(self._host.ctypes.data)


def test_is_device_array_accepts_a_cupy_shaped_object_and_rejects_numpy() -> None:
    host = np.zeros(4, dtype=np.float64)
    assert native_runtime.is_device_array(FakeCupyArray(host)) is True
    assert native_runtime.is_device_array(host) is False
    assert native_runtime.is_device_array(1.5) is False
    assert native_runtime.is_device_array(3) is False


def test_to_ctypes_reads_the_device_arrays_own_pointer() -> None:
    """The ctypes pointer built for a device array must address the SAME bytes as its ``.data.ptr``
    -- proof this does not fall back to copying anything."""
    host = np.arange(4, dtype=np.float64)
    fake = FakeCupyArray(host)
    ptr = native_runtime.to_ctypes(fake, ctypes.c_double, ctypes.c_int64)
    # ctypes.cast gives a POINTER(c_double); reading through it must see the backing array's data.
    values = [ptr[i] for i in range(4)]
    assert values == list(host), values
    assert ctypes.addressof(ptr.contents) == host.ctypes.data


def test_ctype_arg_picks_a_pointer_type_for_a_device_array() -> None:
    fake = FakeCupyArray(np.zeros(1, dtype=np.float32))
    argtype = native_runtime.ctype_arg(fake, ctypes.c_float, ctypes.c_int64)
    assert argtype is ctypes.POINTER(ctypes.c_float)


def test_call_selects_fp64_off_a_device_array_too() -> None:
    """The fp64-vs-fp32 symbol choice reads ``a.dtype`` off every arg; a plain
    ``isinstance(a, np.ndarray)`` gate would have silently bound the fp32 symbol whenever every
    ARRAY argument was a device (cupy) one -- which for ppcg_hip is every call."""
    assert native_runtime.binds_double((FakeCupyArray(np.zeros(1, dtype=np.float64)), 1, 2.0))
    assert not native_runtime.binds_double((FakeCupyArray(np.zeros(1, dtype=np.float32)), 1, 2.0))


def test_an_integer_only_call_binds_fp64() -> None:
    """CoMet and spgemm pass integer arrays only; the fp32 symbol turned their float temporaries and gemm single."""
    assert native_runtime.binds_double((np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int32), 3))
    assert native_runtime.binds_double((np.zeros(4, dtype=np.complex128),))
    assert not native_runtime.binds_double((np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.complex64)))


# PlutoFramework wiring (fake)


class FakeEvent:
    def __init__(self, log: list[str], label: str) -> None:
        self.log = log
        self.label = label

    def record(self) -> None:
        self.log.append(f"record:{self.label}")

    def synchronize(self) -> None:
        self.log.append(f"sync:{self.label}")


def fake_cupy_module(log: list[str]) -> object:
    import types as _types

    events = {"count": 0}

    def make_event() -> FakeEvent:
        events["count"] += 1
        return FakeEvent(log, f"ev{events['count']}")

    def get_elapsed_time(start: FakeEvent, stop: FakeEvent) -> float:
        log.append(f"elapsed:{start.label}-{stop.label}")
        return 1.25

    def asarray(arr: np.ndarray) -> FakeCupyArray:
        log.append("asarray")
        return FakeCupyArray(arr)

    stream = _types.SimpleNamespace(synchronize=lambda: log.append("stream-sync"))
    cuda = _types.SimpleNamespace(
        Event=make_event,
        get_elapsed_time=get_elapsed_time,
        stream=_types.SimpleNamespace(get_current_stream=lambda: stream),
    )
    # ndarray and asnumpy: the device-to-host copy back, as real cupy has them.
    return _types.SimpleNamespace(
        cuda=cuda, asarray=asarray, ndarray=FakeCupyArray, asnumpy=lambda arr: np.asarray(arr._host)
    )


def make_pluto(fname: str) -> pluto_framework.PlutoFramework:
    fw = pluto_framework.PlutoFramework.__new__(pluto_framework.PlutoFramework)
    fw.fname = fname
    fw.column = FRAMEWORKS.entries[fname]
    return fw


def test_ppcg_hip_copy_func_stages_to_device(monkeypatch: pytest.MonkeyPatch) -> None:
    log: list[str] = []
    monkeypatch.setattr(
        "hpcagent_bench.harness.native_python.import_device_array_module",
        lambda: fake_cupy_module(log),
    )
    fw = make_pluto("ppcg_hip")
    copy = fw.copy_func()
    out = copy(np.zeros(4, dtype=np.float64))
    assert isinstance(out, FakeCupyArray)
    assert "asarray" in log
    assert "stream-sync" in log


@pytest.mark.parametrize("fname", ["pluto", "ppcg", "ppcg_cuda"])
def test_every_other_pluto_flavor_keeps_the_host_copy(fname: str) -> None:
    """``ppcg_cuda``/bare ``ppcg`` cannot be exercised on this AMD-only host (ppcg has no AMD
    target of its own for them) and ``pluto`` is a CPU column entirely -- none of the three is
    changed by this fix."""
    fw = make_pluto(fname)
    copy = fw.copy_func()
    arr = np.array([1.0, 2.0])
    out = copy(arr)
    assert isinstance(out, np.ndarray)
    assert out is not arr  # still a COPY, just a host one
    if fname == "pluto":
        assert fw.create_timer(program=None).state is None  # a CPU column keeps the host clock


def test_ppcg_hip_timer_uses_device_events(monkeypatch: pytest.MonkeyPatch) -> None:
    log: list[str] = []
    monkeypatch.setitem(__import__("sys").modules, "cupy", fake_cupy_module(log))
    fw = make_pluto("ppcg_hip")
    from hpcagent_bench.frameworks.framework import Timer

    timer = fw.create_timer(program=None)
    assert isinstance(timer, Timer)
    assert timer.state is not None
    assert len(timer.state) == 2
    fw.start_timer(timer)
    result = fw.stop_timer(timer)
    assert result.native == 1.25
    assert result.python >= 0.0
    assert any(e.startswith("record:") for e in log)
    assert any(e.startswith("sync:") for e in log)


# end-to-end (real hipcc + cupy)

HIP_KERNEL_SRC = textwrap.dedent("""\
    #include <hip/hip_runtime.h>

    extern "C" __global__ void axpy_k(double alpha, const double *A, double *B, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            B[i] = alpha * A[i] + B[i];
        }
    }

    extern "C" void axpy(double alpha, const double *A, double *B, int n) {
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        axpy_k<<<blocks, threads>>>(alpha, A, B, n);
    }
    """)


def test_a_device_pointer_call_runs_a_real_hip_so(tmp_path: pathlib.Path) -> None:
    """End to end, with real hardware: a hand-written HIP .so (standing in for what
    ``device_resident_host`` would leave ppcg's build), called through ``native_runtime``'s device
    pointer path with a REAL cupy array. Proves the whole chain -- stage to device outside a
    bracket, call with a raw device pointer, read the output back -- produces the right numbers,
    not just that the plumbing type-checks.

    Gated the same way ``tests/test_compare_arrays.py::test_real_cupy_grades_as_the_host_does``
    gates its own real-cupy pin (``pytest.importorskip``, no hardware marker): this needs hipcc and
    a device but neither ``ppcg`` (deliberately -- see the module docstring) nor any profiling tool
    the ``amd``/``ppcg`` HARDWARE_GROUPS also demand, so neither fits and both would fail loud here
    for tools this test never touches.
    """
    cupy = pytest.importorskip("cupy")
    if not shutil.which("hipcc"):
        pytest.skip("hipcc not on PATH")
    src = tmp_path / "axpy.hip"
    src.write_text(HIP_KERNEL_SRC)
    so = tmp_path / "libaxpy.so"
    subprocess.run(
        ["hipcc", "-shared", "-fPIC", "-O2", str(src), "-o", str(so)],
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    )
    lib = ctypes.CDLL(str(so))
    n = 4096
    rng = np.random.default_rng(0)
    host_a = rng.standard_normal(n)
    host_b = rng.standard_normal(n)
    expected = 2.0 * host_a + host_b

    dev_a = cupy.asarray(host_a)
    dev_b = cupy.asarray(host_b)
    cupy.cuda.stream.get_current_stream().synchronize()

    lib.axpy.argtypes = [
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]
    lib.axpy.restype = None
    c_a = native_runtime.to_ctypes(dev_a, ctypes.c_double, ctypes.c_int64)
    c_b = native_runtime.to_ctypes(dev_b, ctypes.c_double, ctypes.c_int64)

    start, stop = cupy.cuda.Event(), cupy.cuda.Event()
    start.record()
    lib.axpy(ctypes.c_double(2.0), c_a, c_b, ctypes.c_int(n))
    stop.record()
    stop.synchronize()
    elapsed_ms = cupy.cuda.get_elapsed_time(start, stop)

    result = cupy.asnumpy(dev_b)
    np.testing.assert_allclose(result, expected, rtol=1e-10)
    assert elapsed_ms >= 0.0
