# NumpyToX

Emits a numpy kernel (``<short>_numpy.py``) as C99 / C++ / Pluto input, Fortran, Numba and DaCe
source, plus a ctypes binding JSON for the native targets. The emitted
kernels carry no in-kernel timing -- the harness times each call externally. The Pluto input
wraps the loop nest in ``#pragma scop`` / ``#pragma endscop`` and survives
``polycc --pet --tile`` for the affine subset. The accepted numpy subset is listed in
``CONTRIBUTOR_GUIDE.md`` (section 4).

Each target is its own package under `hpcagent_bench/translators/`; the shared front-end / IR /
lowering sits in `numpyto_common`:

| Target          | Package                |
|-----------------|------------------------|
| shared frontend | `numpyto_common/`      |
| helpers shared by several backends | `numpyto_common/emit_helpers/` |
| C / C++ / Pluto | `numpyto_c/`           |
| DaCe            | `numpyto_c/dace/` |
| Fortran         | `numpyto_fortran/`     |
| Numba           | `numpyto_numba/`       |

## Frontend and Python-backend desugars

`numpyto_common/frontend/` turns the kernel file plus its bench_info JSON into a `KernelIR`
(`parse_kernel` in `__init__.py`). One module per stage: `manifest` (bench_info readers),
`sparse`, `initialize` (companion `initialize()` harvest), `module_constants`, `body_rewrites`
(`native_desugar`), `none_folding`, `axes`, `shape_arith`, `shapes`, `returns`, `inlining`,
`none_guarded`, the stages for helpers that cannot be inlined `helper_params` / `helper_shapes` / `helper_specialize` /
`callsite` / `tuple_helpers` / `helper_kirs`, `int_usage`, and `kernel_ir` (the builder).

`numpyto_common/numpy_desugar/` rewrites numpy forms numba / dace cannot compile
(`desugar_for_python_backend` in `__init__.py`), one module per rewrite family: `ranks`, `kinds`,
`hoist`, `matmul`, `pad`, `einsum`, `fft`, `indexing`, `reductions`, `ufuncs`, `counting`,
`guards`, `constants`, `lists`, `curve_fit`, `linalg`, `eigh`, `ssa`, `numba`, over the shared
`common`.

```python
from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel
from hpcagent_bench.translators.numpyto_common.numpy_desugar import desugar_for_python_backend

kir = parse_kernel(kernel_py, bench_info_json)
numba_src = desugar_for_python_backend(kernel_py.read_text(), kir, backend="numba")
```

## Shared lowering

`numpyto_common/lowering/` rewrites the parsed kernel into plain loops before a native backend
emits it; `lowering.lower(kir)` runs the ordered phases listed in `lowering/pipeline.py` (one
module per rewrite family: `calls`, `constructors`, `views`, `slice_fusion`, `masks`,
`whole_array`, `signature`, ...).

`numpyto_common/lib_nodes/` holds the library expanders the lowering calls: one module per numpy
family (`reductions`, `blas`, `fft`, `linalg`, `contractions`, `scans`, `sorting`, `pad`,
`reshape`, ...), all registered in `lib_nodes/registry.py`. An expander turns
`target = np.<name>(*args)` into the loop nest that replaces it:

```python
import ast

from hpcagent_bench.translators.numpyto_common.lib_nodes import NP_CALL_EXPANDERS

expand = NP_CALL_EXPANDERS[("np", "sum")]
body = ast.Module(body=expand(ast.Name("s"), [ast.Name("A")], {"A": ("N", "M")}), type_ignores=[])
print(ast.unparse(ast.fix_missing_locations(body)))
# s = 0.0
# for __r0 in range(N):
#     for __r1 in range(M):
#         s = s + A[__r0, __r1]
```

To support a new numpy call, add its expander to the family module and register it in
`registry.py`; if its result shape is not the first operand's, add its case to `iter_extent_of`
in `lib_nodes/extents.py`.

## Output shape (C family)

```
<out>/
  <base>.c                     # C99
  <base>.cpp                   # C++ over the same body
  <base>_pluto_input.c         # C99 + #pragma scop markers
  <base>_binding.json          # ctypes signature for the wrapper
  <base>_pluto_binding.json    # Pluto's own (symbols-first) signature
```

The ``c_omp`` / ``cpp_omp`` targets (``EmitRequest(parallel=True)``) write ``<base>_omp.{c,cpp}`` +
``<base>_omp_binding.json`` instead.

## Emitting

```python
from hpcagent_bench.translators.numpyto_common.targets import EmitRequest, emit

emit("c", EmitRequest(kernel=numpy_py, out=out_dir, bench_info=bench_info_json))
```

One call; runs through every step (parse -> IR -> lower -> emit
x 3 targets -> bindings). Idempotent. The bench-info JSON is what
``hpcagent_bench.emit_bridge.bench_info_tempfile`` writes from the kernel's manifest.

## CUDA / HIP

The CUDA / HIP reference is not a NumpyToX backend: it is DaCe's parallel GPU pipeline over the DaCe sibling
(``numpyto_c/dace/``) -- ``pipeline_parallel`` (simplify, then ``ParallelizeLoops`` and map fusion),
``offload_to_gpu`` (every argument array in GPU global memory) and the experimental CUDA/HIP codegen -- rendered as
a self-contained host / device pair whose ``extern "C"`` entry takes device-resident pointers
(``hpcagent_bench/docs/abi_contract.md`` Sec. 10):

```bash
hpcagent-bench dace emit gemm --target hip --pipeline parallel_gpu -o /tmp/gemm_hip   # .cpp + .hip + .build
```

```python
from hpcagent_bench.categories import Language
from hpcagent_bench.harness.agent import gpu_reference_submission

submission = gpu_reference_submission("gemm", Language.HIP)  # host source, device_source, libraries, workspace
```
