# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The single ``polygeist_gpu`` pipeline: ``cgeist`` to affine MLIR, parallelize, map to ROCDL.

Arrays stay in caller memory via XNACK (``HSA_XNACK=1``). Polymer is not run: its ``min``/``max`` bounds
break GPU mapping and unmapped nests would run on the host. cgeist's memref ABI differs from the C
binding, so the MLIR function is renamed ``<fn>_polygeist`` and :func:`shim_source` wraps it in the
original signature. Every failure declines with :class:`NotSupportedByFramework`.
"""

import pathlib
import re
import shutil
import subprocess
import tempfile

from hpcagent_bench import config, flags
from hpcagent_bench.frameworks.errors import NotSupportedByFramework, ToolMissing
from hpcagent_bench.polyhedral.pluto import POLYCC_MEMORY_LIMIT, run_bounded, scop_inputs
from hpcagent_bench.translators.numpyto_c.bindings import BindingArg, read_binding
from hpcagent_bench.translators.numpyto_common.dtypes import SCALAR_KINDS, info_for_kind

__all__ = [
    "CGEIST_ARGS",
    "FRAMEWORK",
    "GPU_LOWERING",
    "GPU_PASSES",
    "TOOLS",
    "run_env",
    "shim_source",
    "transform_scop",
    "transformed_sources",
]

#: Framework name used in decline messages.
FRAMEWORK = "polygeist"

#: cgeist, C scop to affine MLIR; ``--raise-scf-to-affine`` makes loops affine.
CGEIST_ARGS: tuple[str, ...] = ("-S", flags.OPT_LEVEL, "--raise-scf-to-affine")

#: polygeist-opt, GPU: parallel nests to tiled ``gpu.launch_func`` kernels.
GPU_PASSES: tuple[str, ...] = (
    "--affine-parallelize=max-nested=3",
    "--lower-affine",
    "--canonicalize-polygeist",
    "--scf-parallel-loop-tiling=parallel-loop-tile-sizes=16,16,1 no-min-max-bounds=true",
    "--gpu-map-parallel-loops",
    "--convert-parallel-loops-to-gpu",
    "--gpu-kernel-outlining",
    "--lower-affine",
    "--canonicalize",
)

#: polygeist-opt, GPU: kernels to ROCDL for ``<gfx>:xnack+`` and host to LLVM dialect; kernels are
#: then serialized by mlir-opt (``gpu-module-to-binary``), which initializes AMDGPU.
GPU_LOWERING = (
    "builtin.module(gpu.module(strip-debuginfo,convert-scf-to-cf,"
    "convert-gpu-to-rocdl{{chipset={chip} index-bitwidth=64}},reconcile-unrealized-casts),"
    "rocdl-attach-target{{chip={chip} features=+xnack O=3}},gpu-to-llvm,convert-scf-to-cf,finalize-memref-to-llvm,"
    "convert-math-to-llvm,convert-arith-to-llvm,convert-index-to-llvm,convert-cf-to-llvm,convert-func-to-llvm,"
    "reconcile-unrealized-casts)"
)

#: Executables a transform runs.
TOOLS: tuple[str, ...] = ("cgeist", "polygeist-opt", "mlir-opt", "mlir-translate", "clang")

#: The scop's own function: the last ``void <name>(`` before ``#pragma scop``.
FUNCTION_RE = re.compile(r"\bvoid\s+(\w+)\s*\(")


def run_env() -> dict[str, str]:
    """Environment for ``polygeist_gpu``: XNACK must be on at HSA init for host-memory reads."""
    return {"HSA_XNACK": "1"}


def missing_tools() -> list[str]:
    """The :data:`TOOLS` missing from PATH."""
    return [tool for tool in TOOLS if shutil.which(tool) is None]


def scop_function(scop_text: str) -> str:
    """Name of the function holding ``#pragma scop``."""
    names = FUNCTION_RE.findall(scop_text[: scop_text.index("#pragma scop")])
    if not names:
        raise ValueError("no function encloses #pragma scop")
    return names[-1]


def shim_source(function: str, args: list[BindingArg]) -> str:
    """C shim calling MLIR's ``_mlir_ciface_<function>_polygeist`` with one memref descriptor per array."""
    params: list[str] = []
    callee: list[str] = []
    setup: list[str] = []
    call: list[str] = []
    for arg in args:
        if arg.kind in SCALAR_KINDS:
            params.append(f"{info_for_kind(arg.kind).c} {arg.name}")
            callee.append(info_for_kind(arg.kind).c)
            call.append(arg.name)
            continue
        shape = arg.shape or ["1"]
        rank = len(shape)
        strides = [" * ".join(f"(int64_t)({extent})" for extent in shape[i + 1 :]) or "1" for i in range(rank)]
        params.append(f"void *{arg.name}")
        callee.append("void *")
        setup.append(
            f"  struct {{ void *allocated, *aligned; int64_t offset, sizes[{rank}], strides[{rank}]; }} "
            f"d_{arg.name} = {{{arg.name}, {arg.name}, 0, "
            f"{{{', '.join(f'(int64_t)({extent})' for extent in shape)}}}, {{{', '.join(strides)}}}}};"
        )
        call.append(f"&d_{arg.name}")
    return "\n".join(
        [
            "#include <stdbool.h>",
            "#include <stdint.h>",
            f"void _mlir_ciface_{function}_polygeist({', '.join(callee) or 'void'});",
            f"void {function}({', '.join(params)}) {{",
            *setup,
            f"  _mlir_ciface_{function}_polygeist({', '.join(call)});",
            "}",
            "",
        ]
    )


def entry_point(mlir: str, function: str) -> str:
    """Rename ``function`` to ``<function>_polygeist`` and give it MLIR's C interface.

    Only the entry point: prelude helpers appear in every precision's module and would collide.
    """
    head, sep, rest = mlir.partition(f"func.func @{function}(")
    if not sep:
        raise ValueError(f"cgeist emitted no function {function}")
    signature, brace, body = rest.partition(" {\n")
    if " attributes {" in signature:
        signature = signature.replace(" attributes {", " attributes {llvm.emit_c_interface, ", 1)
    else:
        signature += " attributes {llvm.emit_c_interface}"
    return f"{head}func.func @{function}_polygeist({signature}{brace}{body}"


def run_tool(cmd: list[str], scop: pathlib.Path, base: str) -> subprocess.CompletedProcess:
    """One pipeline step under Pluto's time bound; failure declines with the tool's stderr."""
    try:
        proc = run_bounded(
            cmd,
            cwd=str(scop.parent),
            timeout=config.current().oracle.polycc_timeout(base),
            memory_limit=POLYCC_MEMORY_LIMIT,
        )
    except subprocess.TimeoutExpired as err:
        raise NotSupportedByFramework(FRAMEWORK, base, f"{pathlib.Path(cmd[0]).name} timed out on {scop.name}") from err
    if proc.returncode != 0:
        raise NotSupportedByFramework(
            FRAMEWORK, base, f"{pathlib.Path(cmd[0]).name} rejected {scop.name}: {proc.stderr.strip()[-500:]}"
        )
    return proc


def transform_scop(scop: pathlib.Path, base: str) -> list[pathlib.Path]:
    """Output paths ``[.ll, _shim.c]`` for one scop."""
    function = scop_function(scop.read_text())
    precision = re.search(r"_(fp\d+)_", scop.name)
    binding_path = scop.parent / f"{base}_{precision.group(1) if precision else ''}_pluto_binding.json"
    if not binding_path.is_file():
        raise NotSupportedByFramework(FRAMEWORK, base, f"no pluto binding {binding_path.name} for {scop.name}")
    final = scop.parent / f"{scop.stem}_polygeist_gpu"
    # Build in a scratch dir beside the scop; atomic replace publishes only complete outputs.
    with tempfile.TemporaryDirectory(dir=scop.parent, prefix=".polygeist_gpu_") as scratch:
        stem = pathlib.Path(scratch) / final.name
        affine = stem.with_suffix(".affine.mlir")
        lowered = stem.with_suffix(".llvm.mlir")
        resource_dir = run_tool(["clang", "-print-resource-dir"], scop, base).stdout.strip()
        run_tool(
            [
                "cgeist",
                str(scop),
                *CGEIST_ARGS,
                f"--function={function}",
                f"-resource-dir={resource_dir}",
                "-o",
                str(affine),
            ],
            scop,
            base,
        )
        affine.write_text(entry_point(affine.read_text(), function))
        mapped = stem.with_suffix(".gpu.mlir")
        run_tool(["polygeist-opt", str(affine), *GPU_PASSES, "-o", str(mapped)], scop, base)
        if "gpu.launch_func" not in mapped.read_text():
            raise NotSupportedByFramework(FRAMEWORK, base, f"no loop nest of {scop.name} maps to the GPU")
        hosted = stem.with_suffix(".host.mlir")
        pipeline = GPU_LOWERING.format(chip=flags.detect_gfx())
        run_tool(["polygeist-opt", str(mapped), f"--pass-pipeline={pipeline}", "-o", str(hosted)], scop, base)
        run_tool(["mlir-opt", str(hosted), "--gpu-module-to-binary", "-o", str(lowered)], scop, base)
        ll = stem.with_suffix(".ll")
        run_tool(["mlir-translate", "--mlir-to-llvmir", str(lowered), "-o", str(ll)], scop, base)
        shim = stem.parent / f"{stem.name}_shim.c"
        shim.write_text(shim_source(function, read_binding(binding_path).args))
        published = [final.with_suffix(".ll"), final.parent / f"{final.name}_shim.c"]
        ll.replace(published[0])
        shim.replace(published[1])
    return published


def transformed_sources(cpp_backend: pathlib.Path, base: str) -> list[pathlib.Path]:
    """LLVM IR and C shims compiled by ``polygeist_gpu``, regenerated every build.

    Declines when a tool is missing, no scop was emitted, or any pipeline step fails.
    """
    scops = scop_inputs(cpp_backend, base)
    if not scops:
        raise NotSupportedByFramework(FRAMEWORK, base, "the translator emitted no #pragma scop for this kernel")
    missing = missing_tools()
    if missing:
        raise ToolMissing(FRAMEWORK, base, f"not on PATH: {', '.join(missing)}")
    try:
        return [path for scop in scops for path in transform_scop(scop, base)]
    except ValueError as exc:  # no function around the scop, or cgeist emitted none to rename
        raise NotSupportedByFramework(FRAMEWORK, base, str(exc)) from None
